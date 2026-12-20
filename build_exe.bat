@echo off
cd /d "%~dp0"
call .venv\Scripts\activate.bat
python -m pip install --upgrade pyinstaller

echo Building standalone Cadence.exe (windowed / zero console)...
pyinstaller --noconfirm --clean --windowed --name Cadence ^
  --icon cadence\assets\cadence.ico ^
  --add-data "cadence\assets;cadence\assets" ^
  --collect-all onnx_asr ^
  --hidden-import uiautomation ^
  --hidden-import pynput.keyboard._win32 ^
  --hidden-import pynput.mouse._win32 ^
  --exclude-module PIL ^
  --hidden-import cadence.ui.icons ^
  cadence\__main__.py

rem Slim trim: Qt translations + software OpenGL are unused by this widgets app
rmdir /s /q dist\Cadence\_internal\PySide6\translations 2>nul
del /q dist\Cadence\_internal\PySide6\opengl32sw.dll 2>nul

echo.
echo [DONE] Standalone Windows app built at: dist\Cadence\Cadence.exe
pause
