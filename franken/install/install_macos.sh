#!/bin/sh
# FrankenStrata Studio installer for macOS (Apple Silicon — no sudo required).
#
# Usage:
#   sh franken/install/install_macos.sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR="${FRANKEN_REPO_DIR:-$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)}"
INSTALL_DIR="${FRANKEN_INSTALL_DIR:-$HOME/Library/Application Support/FrankenStrata}"
BIN_DIR="${FRANKEN_BIN_DIR:-$HOME/.local/bin}"
APPS_DIR="${FRANKEN_APPS_DIR:-$HOME/Applications}"

die() { printf 'frankenstrata installer: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Darwin" ] || die "this installer is for macOS (on Linux use install_linux.sh; on Windows use install_windows.ps1)."
[ -f "$REPO_DIR/franken/app/studio.py" ] || die "could not find franken/app/studio.py under $REPO_DIR"

ARCH=$(uname -m)
if [ "$ARCH" != "arm64" ] && [ "$ARCH" != "aarch64" ]; then
  printf 'Warning: Strata for macOS targets Apple Silicon (M1 or newer); detected %s.\n' "$ARCH" >&2
fi

PY=""
for cand in python3 /opt/homebrew/bin/python3 /usr/local/bin/python3; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
      PY=$(command -v "$cand")
      break
    fi
  fi
done
[ -n "$PY" ] || die "Python 3.10 or newer is required (e.g.: brew install python)."

printf 'FrankenStrata Studio macOS Installer\n'
printf '  Repository : %s\n' "$REPO_DIR"
printf '  Install dir: %s\n' "$INSTALL_DIR"

mkdir -p "$INSTALL_DIR/logs" "$BIN_DIR" "$APPS_DIR"

VENV_DIR="$INSTALL_DIR/venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  printf '  Creating virtual environment at %s...\n' "$VENV_DIR"
  "$PY" -m venv "$VENV_DIR"
fi

if [ -f "$REPO_DIR/terminal/requirements.txt" ]; then
  printf '  Installing Strata runtime Python dependencies...\n'
  "$VENV_DIR/bin/python" -m pip install --quiet -r "$REPO_DIR/terminal/requirements.txt"
fi

CFG_FILE="$INSTALL_DIR/studio-config.json"
if [ ! -f "$CFG_FILE" ]; then
  cat >"$CFG_FILE" <<'EOF'
{
  "ram_limit_pct": 75,
  "ram_trim_enabled": true,
  "ram_hard_cap": true,
  "model_dirs": [],
  "engine_dirs": [],
  "lib_dirs": []
}
EOF
fi

# CLI wrapper in ~/.local/bin/frankenstrata
LAUNCHER="$BIN_DIR/frankenstrata"
cat >"$LAUNCHER" <<EOF
#!/bin/sh
export PYTHONPATH="$REPO_DIR\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$VENV_DIR/bin/python" "$REPO_DIR/franken/app/studio.py" --config-dir "$INSTALL_DIR" "\$@"
EOF
chmod +x "$LAUNCHER"

# Native ~/Applications/FrankenStrata.app bundle
APP_BUNDLE="$APPS_DIR/FrankenStrata.app"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

cat >"$APP_BUNDLE/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key>
  <string>FrankenStrata</string>
  <key>CFBundleDisplayName</key>
  <string>FrankenStrata</string>
  <key>CFBundleIdentifier</key>
  <string>org.frankenstrata.studio</string>
  <key>CFBundleVersion</key>
  <string>0.2.33</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleExecutable</key>
  <string>FrankenStrata</string>
  <key>LSMinimumSystemVersion</key>
  <string>14.0</string>
</dict>
</plist>
EOF

cat >"$APP_BUNDLE/Contents/MacOS/FrankenStrata" <<EOF
#!/bin/sh
export PYTHONPATH="$REPO_DIR\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$VENV_DIR/bin/python" "$REPO_DIR/franken/app/studio.py" --config-dir "$INSTALL_DIR"
EOF
chmod +x "$APP_BUNDLE/Contents/MacOS/FrankenStrata"

printf '\nInstalled FrankenStrata Studio.\n'
printf '  App bundle: %s\n' "$APP_BUNDLE"
printf '  CLI       : %s\n' "$LAUNCHER"
