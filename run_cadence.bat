@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m cadence
) else (
    echo Virtual environment not found. Running install_windows.bat first...
    call install_windows.bat
    start "" ".venv\Scripts\pythonw.exe" -m cadence
)
