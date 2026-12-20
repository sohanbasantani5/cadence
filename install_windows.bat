@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
echo ============================================
echo   Cadence - Windows Setup (Local Speech Engine)
echo ============================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python 3.10+ not found in PATH. Install Python 3.11+ from python.org first.
    pause
    exit /b 1
)

if not exist ".venv" (
    echo Creating virtual environment ^(.venv^)...
    python -m venv .venv
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo Installing slim CPU-only dependencies...
python -m pip install -r requirements.txt

:DEPS_DONE
echo.
echo [DONE] Cadence is installed!
echo Run "run_cadence.bat" to launch Cadence in the background.
echo Optional: Run "build_exe.bat" to compile a standalone Cadence.exe.
pause
