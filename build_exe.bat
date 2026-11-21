@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m pip install --upgrade pyinstaller

echo Building standalone Cadence.exe (windowed / zero console)...
pyinstaller --noconfirm --clean --windowed --name Cadence ^
  --icon cadence\assets\cadence.ico ^
  --add-data "cadence\assets;cadence\assets" ^
  --collect-all onnx_asr ^
  --collect-binaries nvidia ^
  --hidden-import uiautomation ^
  --hidden-import cadence.ui.icons ^
  cadence\__main__.py

echo.
echo [DONE] Standalone Windows app built at: dist\Cadence\Cadence.exe
pause
