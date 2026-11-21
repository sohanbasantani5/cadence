#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=== Building Cadence.app + Cadence-macOS.dmg ==="
python3 -m venv .venv-mac
source .venv-mac/bin/activate
pip install --upgrade pip
pip install -r requirements-mac.txt pyinstaller

# Build native macOS .icns from cadence_icon.png
ICONSET="build/Cadence.iconset"
rm -rf "$ICONSET" && mkdir -p "$ICONSET"
for sz in 16 32 64 128 256 512; do
  sips -z $sz $sz cadence/assets/cadence_icon.png --out "$ICONSET/icon_${sz}x${sz}.png" >/dev/null
  sips -z $((sz*2)) $((sz*2)) cadence/assets/cadence_icon.png --out "$ICONSET/icon_${sz}x${sz}@2x.png" >/dev/null || true
done
iconutil -c icns "$ICONSET" -o cadence/assets/cadence.icns

pyinstaller --noconfirm --windowed --name Cadence \
  --icon cadence/assets/cadence.icns \
  --add-data "cadence/assets:cadence/assets" \
  --collect-all onnx_asr \
  --osx-bundle-identifier com.cadence.app \
  cadence/__main__.py

# Package drag-and-drop DMG
mkdir -p dist/dmg_stage
rm -rf dist/dmg_stage/*
cp -R dist/Cadence.app dist/dmg_stage/
ln -s /Applications dist/dmg_stage/Applications
hdiutil create -volname "Cadence" -srcfolder dist/dmg_stage -ov -format UDZO dist/Cadence-macOS.dmg
echo "DONE: dist/Cadence-macOS.dmg"
