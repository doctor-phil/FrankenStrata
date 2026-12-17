# FrankenStrata Studio Installers

Zero-admin installers for **Windows**, **Linux (Ubuntu / Debian / Fedora / Arch)**, and **macOS (Apple Silicon)**.

Each installer creates an isolated Python virtual environment, installs Strata's server runtime requirements, and creates native OS desktop/application entrypoints for **FrankenStrata Studio** (`franken/app/studio.py` or `strata franken app`). No user-specific paths are stored in the repository; your local model directories, engine directories, pool layouts, and RAM limit live in your OS user configuration folder.

## Windows

Double-click `franken\install\install_windows.cmd`, or run in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File franken\install\install_windows.ps1
```

Optional custom install location (e.g. a secondary drive):

```powershell
powershell -ExecutionPolicy Bypass -File franken\install\install_windows.ps1 -InstallDir D:\FrankenStrata
```

Creates:
- Desktop shortcut (`FrankenStrata.lnk`) and Start Menu shortcut
- `<InstallDir>\FrankenStrata.cmd`
- `<InstallDir>\studio-config.json`

## Linux (Ubuntu / Debian / Fedora / Arch)

```sh
sh franken/install/install_linux.sh
```

Creates:
- `~/.local/bin/frankenstrata`
- `~/.local/share/applications/frankenstrata.desktop` (and `~/Desktop/FrankenStrata.desktop` if `~/Desktop` exists)
- `${XDG_DATA_HOME:-~/.local/share}/frankenstrata/studio-config.json`

## macOS (Apple Silicon)

```sh
sh franken/install/install_macos.sh
```

Creates:
- `~/Applications/FrankenStrata.app`
- `~/.local/bin/frankenstrata`
- `~/Library/Application Support/FrankenStrata/studio-config.json`

## Features

- **Flexible N-GPU / CPU Pool Builder:** Group any subset of GPUs (plus optional CPU workers) into 1 combined pool, separate per-GPU pools, or arbitrary multi-pool layouts (for example, GPU 0 + GPU 1 in Pool 1 and GPU 2 in Pool 2).
- **All Strata-Supported Models:** Browse and fit-check every Strata model family (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `Hy4-Flash`, `Qwen3.8-Flash-Next`, `Ling-3.2-Air`, `Qwen3.6-35B-A3B`, `Ornith-1.5-35B-A3B`), including models not yet downloaded, with inline Strata download support.
- **System RAM Governor & Hard Limit Slider (25%–95%, default 75%):**
  - **Windows:** Evicts dead already-in-VRAM file-mapped pages to OS Standby Cache right after each model loads (`EmptyWorkingSet`) and applies an OS physical working-set hard cap (`SetProcessWorkingSetSizeEx` with `QUOTA_LIMITS_HARDWS_MAX_ENABLE`) without counting WDDM GPU VRAM commit, preventing Modified Page List / pagefile freezes while keeping full decode speed and simultaneous multi-model hosting.
  - **Linux:** Uses user cgroup v2 `MemoryHigh`/`MemoryMax` (`systemd-run --user --scope`) when available alongside engine RAM budgets.
  - **macOS:** Uses unified-memory-aware RAM/VRAM budgeting without double-counting Apple Silicon memory.
