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

echo Installing shared dependencies...
python -m pip install "PySide6>=6.7.0" "sounddevice>=0.4.7" "numpy>=1.26.0" "httpx>=0.27.0" "pyperclip>=1.9.0"
python -m pip install "uiautomation>=2.0.20; sys_platform == 'win32'"

echo.
echo Detecting NVIDIA GPU via nvidia-smi...
where nvidia-smi >nul 2>nul
if errorlevel 1 goto NO_NVIDIA

nvidia-smi --query-gpu=name --format=csv,noheader >nul 2>nul
if errorlevel 1 goto NO_NVIDIA

echo [GPU] NVIDIA detected - installing CUDA / TensorRT-ready ONNX packages...
python -m pip install "onnx-asr[gpu,hub]>=0.6.0" onnxruntime-gpu==1.20.2
python -m pip install nvidia-cublas-cu12 nvidia-cudnn-cu12 nvidia-cuda-runtime-cu12 nvidia-cufft-cu12 msvc-runtime
goto DEPS_DONE

:NO_NVIDIA
echo [CPU] No NVIDIA GPU detected - installing lightweight CPU-only engine...
python -m pip install "onnx-asr[cpu,hub]>=0.6.0" onnxruntime

:DEPS_DONE
echo.
echo [DONE] Cadence is installed!
echo Run "run_cadence.bat" to launch Cadence in the background.
echo Optional: Run "build_exe.bat" to compile a standalone Cadence.exe.
pause
