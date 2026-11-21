#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"

echo "=== Installing Cadence on Linux Mint / Ubuntu ==="
sudo apt-get update -qq
sudo apt-get install -y python3-venv python3-pip libportaudio2 xdotool xclip pulseaudio-utils

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-linux.txt

echo "[DONE] Launch Cadence anytime with: .venv/bin/python -m cadence"
