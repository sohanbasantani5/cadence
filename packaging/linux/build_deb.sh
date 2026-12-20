#!/usr/bin/env bash
# Build cadence-linux-mint-v3.0.0_amd64.deb  (Linux Mint / Ubuntu, X11)
#
#   bash packaging/linux/build_deb.sh
#
# Output: dist/cadence-linux-mint-v3.0.0_amd64.deb
#
# The package installs the Cadence Python package into /opt/cadence and a small
# launcher at /usr/bin/cadence. DEBIAN/postinst creates a CPU-only virtualenv in
# ~/.local/share/Cadence/venv for the user who ran `sudo apt install ...` (the
# launcher also self-heals the venv on first run if postinst could not). No user
# database, API keys, models or meetings are ever packaged.
set -eu
cd "$(dirname "$0")/../.."   # repository root

VERSION="3.0.0"
PKG="cadence-linux-mint-v${VERSION}_amd64"
STAGE="build/deb_stage/${PKG}"

rm -rf "$STAGE"
mkdir -p "$STAGE/DEBIAN" \
         "$STAGE/opt/cadence" \
         "$STAGE/usr/bin" \
         "$STAGE/usr/share/applications" \
         "$STAGE/usr/share/icons/hicolor/512x512/apps"

# ---- payload ---------------------------------------------------------------
cp -r cadence "$STAGE/opt/cadence/"
rm -rf "$STAGE/opt/cadence/cadence/__pycache__"
find "$STAGE/opt/cadence" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
cp requirements-linux.txt "$STAGE/opt/cadence/"

if [ -f cadence/assets/cadence_icon.png ]; then
  cp cadence/assets/cadence_icon.png "$STAGE/usr/share/icons/hicolor/512x512/apps/cadence.png"
fi

# ---- launcher --------------------------------------------------------------
cat > "$STAGE/usr/bin/cadence" <<'EOF'
#!/usr/bin/env bash
# Cadence launcher: runs the app from a per-user, CPU-only virtualenv.
set -eu
APP_HOME="${XDG_DATA_HOME:-$HOME/.local/share}/Cadence"
VENV="$APP_HOME/venv"
mkdir -p "$APP_HOME"
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" install --upgrade pip
  "$VENV/bin/pip" install -r /opt/cadence/requirements-linux.txt
fi
export PYTHONPATH="/opt/cadence:${PYTHONPATH:-}"
exec "$VENV/bin/python" -m cadence "$@"
EOF
chmod 755 "$STAGE/usr/bin/cadence"

# ---- desktop entry ---------------------------------------------------------
cat > "$STAGE/usr/share/applications/cadence.desktop" <<'EOF'
[Desktop Entry]
Name=Cadence
Comment=Local-first AI Voice Dictation
Exec=/usr/bin/cadence
Icon=cadence
Terminal=false
Type=Application
Categories=Utility;AudioVideo;
StartupWMClass=Cadence
Keywords=dictation;speech;transcription;voice;
EOF

# ---- control ---------------------------------------------------------------
cat > "$STAGE/DEBIAN/control" <<EOF
Package: cadence-dictation
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: amd64
Maintainer: Sohan Basantani <sohan@cadence.local>
Depends: python3, python3-venv, python3-pip, python3-dev, libxcb-cursor0, libportaudio2, xdotool, xclip, libxkbcommon-x11-0, libegl1, libgl1
Recommends: pulseaudio-utils
Description: Cadence - Local-first AI voice dictation for Linux Mint & Ubuntu
 Fast voice-to-text dictation powered by local NVIDIA Parakeet v3 / Canary ONNX
 models (CPU only) with fast LLM self-correction, a 48-hour local vault, a custom
 dictionary and local meeting recording.
EOF

# ---- postinst: CPU-only venv for the installing user ------------------------
cat > "$STAGE/DEBIAN/postinst" <<'EOF'
#!/bin/sh
set -e
# Find the desktop user who invoked sudo apt / gdebi, if any.
TARGET_USER="${SUDO_USER:-}"
if [ -z "$TARGET_USER" ] || [ "$TARGET_USER" = "root" ]; then
  TARGET_USER="$(logname 2>/dev/null || true)"
fi
if [ -n "$TARGET_USER" ] && [ "$TARGET_USER" != "root" ]; then
  USER_HOME="$(getent passwd "$TARGET_USER" | cut -d: -f6)"
  if [ -n "$USER_HOME" ] && [ -d "$USER_HOME" ]; then
    APP_HOME="$USER_HOME/.local/share/Cadence"
    VENV="$APP_HOME/venv"
    mkdir -p "$APP_HOME"
    chown -R "$TARGET_USER": "$APP_HOME" 2>/dev/null || true
    # Best effort: an offline install must not fail the package; the launcher retries.
    su - "$TARGET_USER" -c "python3 -m venv '$VENV' && '$VENV/bin/pip' install --upgrade pip && '$VENV/bin/pip' install -r /opt/cadence/requirements-linux.txt" || \
      echo "Cadence: dependency setup deferred - the launcher finishes it on first run."
  fi
fi
# Refresh the menu cache when the tool is present.
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database -q /usr/share/applications || true
fi
exit 0
EOF
chmod 755 "$STAGE/DEBIAN/postinst"

# ---- build -----------------------------------------------------------------
mkdir -p dist
dpkg-deb --build --root-owner-group "$STAGE" "dist/${PKG}.deb"
echo "DONE: dist/${PKG}.deb"
