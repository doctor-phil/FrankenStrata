#!/bin/sh
# FrankenStrata Studio installer for Linux (Ubuntu, Debian, Fedora, Arch — no sudo required).
#
# Usage:
#   sh franken/install/install_linux.sh
#   FRANKEN_INSTALL_DIR="$HOME/FrankenStrata" sh franken/install/install_linux.sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_DIR="${FRANKEN_REPO_DIR:-$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)}"
INSTALL_DIR="${FRANKEN_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/frankenstrata}"
BIN_DIR="${FRANKEN_BIN_DIR:-$HOME/.local/bin}"
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

die() { printf 'frankenstrata installer: %s\n' "$*" >&2; exit 1; }

[ "$(uname -s)" = "Linux" ] || die "this installer is for Linux (on macOS use install_macos.sh; on Windows use install_windows.ps1)."
[ -f "$REPO_DIR/franken/app/studio.py" ] || die "could not find franken/app/studio.py under $REPO_DIR"

PY=""
for cand in python3 python; do
  if command -v "$cand" >/dev/null 2>&1; then
    if "$cand" -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>/dev/null; then
      PY=$(command -v "$cand")
      break
    fi
  fi
done
[ -n "$PY" ] || die "Python 3.10 or newer is required (install python3 and python3-venv, e.g.: sudo apt install python3 python3-venv)."

printf 'FrankenStrata Studio Linux Installer\n'
printf '  Repository : %s\n' "$REPO_DIR"
printf '  Install dir: %s\n' "$INSTALL_DIR"

mkdir -p "$INSTALL_DIR/logs" "$BIN_DIR" "$APPS_DIR"

VENV_DIR="$INSTALL_DIR/venv"
if [ ! -x "$VENV_DIR/bin/python" ]; then
  printf '  Creating virtual environment at %s...\n' "$VENV_DIR"
  "$PY" -m venv "$VENV_DIR" || die "python3 -m venv failed (on Ubuntu/Debian run: sudo apt install python3-venv)."
fi

if [ -f "$REPO_DIR/terminal/requirements.txt" ]; then
  printf '  Installing Strata runtime Python dependencies...\n'
  "$VENV_DIR/bin/python" -m pip install --quiet -r "$REPO_DIR/terminal/requirements.txt"
fi

# Seed default studio-config.json if absent.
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

# CLI & GUI wrapper in ~/.local/bin/frankenstrata
LAUNCHER="$BIN_DIR/frankenstrata"
cat >"$LAUNCHER" <<EOF
#!/bin/sh
export PYTHONPATH="$REPO_DIR\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$VENV_DIR/bin/python" "$REPO_DIR/franken/app/studio.py" --config-dir "$INSTALL_DIR" "\$@"
EOF
chmod +x "$LAUNCHER"

# XDG Desktop entry for Ubuntu / GNOME / KDE application menu
DESKTOP_FILE="$APPS_DIR/frankenstrata.desktop"
cat >"$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=FrankenStrata
Comment=Cross-vendor multi-GPU model pool launcher and RAM governor
Exec="$LAUNCHER"
Terminal=false
Categories=Development;Science;Utility;
StartupNotify=true
EOF
chmod +x "$DESKTOP_FILE"

if [ -d "$HOME/Desktop" ]; then
  cp "$DESKTOP_FILE" "$HOME/Desktop/FrankenStrata.desktop"
  chmod +x "$HOME/Desktop/FrankenStrata.desktop"
  if command -v gio >/dev/null 2>&1; then
    gio set "$HOME/Desktop/FrankenStrata.desktop" metadata::trusted true 2>/dev/null || true
  fi
fi

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APPS_DIR" 2>/dev/null || true
fi

printf '\nInstalled FrankenStrata Studio.\n'
printf '  Command : %s\n' "$LAUNCHER"
printf '  Desktop : %s\n' "$DESKTOP_FILE"
printf '  (Ensure %s is on your PATH.)\n' "$BIN_DIR"
