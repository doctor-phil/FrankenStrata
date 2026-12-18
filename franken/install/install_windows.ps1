<#
.SYNOPSIS
  Installs FrankenStrata Studio on Windows (no administrator rights required).

.DESCRIPTION
  Creates an isolated Python virtual environment, installs Strata server runtime
  dependencies, creates a launch script, Start Menu entry, and Desktop shortcut
  for FrankenStrata Studio (flexible multi-GPU/CPU pool builder + hard RAM cap).

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File franken\install\install_windows.ps1
  powershell -ExecutionPolicy Bypass -File franken\install\install_windows.ps1 -InstallDir D:\FrankenStrata
#>
[CmdletBinding()]
param(
    [string]$InstallDir = "",
    [string]$RepoDir = "",
    [string[]]$ModelDirs = @(),
    [string[]]$EngineDirs = @(),
    [string[]]$LibDirs = @(),
    [switch]$NoShortcut
)

$ErrorActionPreference = 'Stop'

if (-not $RepoDir) {
    $RepoDir = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
} else {
    $RepoDir = (Resolve-Path $RepoDir).Path
}
if (-not (Test-Path -LiteralPath (Join-Path $RepoDir 'franken\app\studio.py'))) {
    throw "Could not find franken\app\studio.py under RepoDir: $RepoDir"
}

if (-not $InstallDir) {
    $localApp = if ($env:LOCALAPPDATA) { $env:LOCALAPPDATA } else { Join-Path $HOME 'AppData\Local' }
    $InstallDir = Join-Path $localApp 'FrankenStrata'
}

Write-Host "FrankenStrata Studio Windows Installer"
Write-Host "  Repository : $RepoDir"
Write-Host "  Install dir: $InstallDir"

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $InstallDir 'logs') | Out-Null

# Locate Python 3.10+
$py = $null
foreach ($cand in @('python', 'py')) {
    $cmd = Get-Command $cand -ErrorAction SilentlyContinue
    if ($cmd) {
        $ver = if ($cand -eq 'py') { & $cmd.Source -3 -c "import sys; print(sys.version_info >= (3, 10))" 2>$null } else { & $cmd.Source -c "import sys; print(sys.version_info >= (3, 10))" 2>$null }
        if ($ver -match 'True') {
            $py = if ($cand -eq 'py') { (& $cmd.Source -3 -c "import sys; print(sys.executable)").Trim() } else { $cmd.Source }
            break
        }
    }
}
if (-not $py) {
    throw "Python 3.10 or newer was not found on PATH. Install Python 3.10+ and re-run this installer."
}

$venvDir = Join-Path $InstallDir 'venv'
$venvPy = Join-Path $venvDir 'Scripts\python.exe'
$venvPyw = Join-Path $venvDir 'Scripts\pythonw.exe'

if (-not (Test-Path -LiteralPath $venvPy)) {
    Write-Host "  Creating virtual environment at $venvDir..."
    & $py -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw "Failed to create Python virtual environment." }
}

$reqFile = Join-Path $RepoDir 'terminal\requirements.txt'
if (Test-Path -LiteralPath $reqFile) {
    Write-Host "  Ensuring Strata runtime Python dependencies..."
    & $venvPy -m pip install --quiet -r $reqFile
    if ($LASTEXITCODE -ne 0) { throw "Failed to install Python dependencies from $reqFile." }
}

# Seed or merge studio-config.json with any discovered/explicit model, engine, and runtime lib dirs.
$cfgPath = Join-Path $InstallDir 'studio-config.json'
$cfg = @{}
if (Test-Path -LiteralPath $cfgPath) {
    try {
        $raw = Get-Content -LiteralPath $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
        foreach ($prop in $raw.PSObject.Properties) { $cfg[$prop.Name] = $prop.Value }
    } catch { }
}

function Merge-UniqueDirs([object]$existing, [string[]]$extra) {
    $list = New-Object System.Collections.Generic.List[string]
    if ($existing) {
        foreach ($item in @($existing)) {
            if ($item -and -not $list.Contains([string]$item)) { $list.Add([string]$item) }
        }
    }
    foreach ($item in $extra) {
        if ($item -and (Test-Path -LiteralPath $item) -and -not $list.Contains($item)) { $list.Add($item) }
    }
    return ,$list.ToArray()
}

# Auto-detect optional local toolchain runtime bins inside $InstallDir if present.
$autoLibs = @(
    (Join-Path $InstallDir 'toolchains\intel\Library\bin'),
    (Join-Path $InstallDir 'toolchains\hip\Lib\site-packages\_rocm_sdk_devel\bin'),
    (Join-Path $InstallDir 'toolchains\hip\Lib\site-packages\_rocm_sdk_core\bin')
)
$autoEngines = @(
    (Join-Path $InstallDir 'engines'),
    (Join-Path $InstallDir 'builds')
)

$cfg['model_dirs'] = Merge-UniqueDirs $cfg['model_dirs'] $ModelDirs
$cfg['engine_dirs'] = Merge-UniqueDirs $cfg['engine_dirs'] ($EngineDirs + $autoEngines)
$cfg['lib_dirs'] = Merge-UniqueDirs $cfg['lib_dirs'] ($LibDirs + $autoLibs)
if (-not $cfg.ContainsKey('ram_limit_pct')) { $cfg['ram_limit_pct'] = 75 }
if (-not $cfg.ContainsKey('ram_trim_enabled')) { $cfg['ram_trim_enabled'] = $true }
if (-not $cfg.ContainsKey('ram_hard_cap')) { $cfg['ram_hard_cap'] = $true }

$cfgJson = $cfg | ConvertTo-Json -Depth 10
[IO.File]::WriteAllText($cfgPath, $cfgJson + "`n", [Text.UTF8Encoding]::new($false))

# Write launcher .cmd wrapper (no console window flash when using pythonw.exe).
$studioEntry = Join-Path $RepoDir 'franken\app\studio.py'
$launchExe = if (Test-Path -LiteralPath $venvPyw) { $venvPyw } else { $venvPy }
$cmdPath = Join-Path $InstallDir 'FrankenStrata.cmd'
$cmdBody = @"
@echo off
setlocal
set "PYTHONPATH=$RepoDir;%PYTHONPATH%"
start "" "$launchExe" "$studioEntry" --config-dir "$InstallDir" %*
"@
[IO.File]::WriteAllText($cmdPath, $cmdBody, [Text.UTF8Encoding]::new($false))

if (-not $NoShortcut) {
    $shell = New-Object -ComObject WScript.Shell
    $desktop = [Environment]::GetFolderPath('Desktop')
    $startMenu = Join-Path ([Environment]::GetFolderPath('Programs')) 'FrankenStrata.lnk'
    $argsStr = "`"$studioEntry`" --config-dir `"$InstallDir`""
    foreach ($lnkPath in @((Join-Path $desktop 'FrankenStrata.lnk'), $startMenu)) {
        if ($lnkPath) {
            $sc = $shell.CreateShortcut($lnkPath)
            $sc.TargetPath = $launchExe
            $sc.Arguments = $argsStr
            $sc.WorkingDirectory = $InstallDir
            $sc.Description = 'FrankenStrata Studio — Cross-vendor multi-GPU model pool launcher'
            $sc.Save()
            Write-Host "  Shortcut   : $lnkPath"
        }
    }
}

Write-Host ""
Write-Host "Installed FrankenStrata Studio."
Write-Host "  Double-click: $cmdPath (or Desktop shortcut FrankenStrata)"
