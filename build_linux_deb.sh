#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"

VERSION="2.0.0"
PKG="cadence-linux-mint-v${VERSION}_amd64"
STAGE="build/deb_stage/${PKG}"
rm -rf "$STAGE"
mkdir -p "$STAGE/DEBIAN" \
         "$STAGE/opt/cadence" \
         "$STAGE/usr/bin" \
         "$STAGE/usr/share/applications" \
         "$STAGE/usr/share/icons/hicolor/512x512/apps"

cp -r cadence "$STAGE/opt/cadence/"
cp requirements-linux.txt "$STAGE/opt/cadence/"
cp cadence/assets/cadence_icon.png "$STAGE/usr/share/icons/hicolor/512x512/apps/cadence.png"

cat > "$STAGE/DEBIAN/control" <<EOF
Package: cadence-dictation
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: amd64
Maintainer: Sohan Basantani <sohan@cadence.local>
Depends: python3 (>= 3.10), python3-venv, libportaudio2, xdotool, xclip
Description: Cadence — Local-first AI voice dictation for Linux Mint & Ubuntu
 Fast voice-to-text dictation powered by local NVIDIA Parakeet v3 / Canary ONNX
 models with fast LLM self-correction, 48-hour local vault, and custom dictionary.
EOF

cat > "$STAGE/usr/bin/cadence" <<'EOF'
#!/usr/bin/env bash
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

cat > "$STAGE/usr/share/applications/cadence.desktop" <<EOF
[Desktop Entry]
Name=Cadence
Comment=Local-first AI Voice Dictation
Exec=/usr/bin/cadence
Icon=cadence
Terminal=false
Type=Application
Categories=Utility;AudioVideo;
StartupWMClass=Cadence
EOF

mkdir -p dist
dpkg-deb --build --root-owner-group "$STAGE" "dist/${PKG}.deb"
echo "DONE: dist/${PKG}.deb"
