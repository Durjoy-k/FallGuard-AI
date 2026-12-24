@echo off
title Human Fall Detection - Friend PC Setup (NVIDIA GPU)
cd /d "%~dp0"

echo =======================================================
echo   Human Fall Detection - GPU Environment Setup
echo =======================================================
echo.
echo Prerequisite: Python 3.10 installed (with "Add Python to PATH")
echo               and NVIDIA GPU drivers updated.
echo.

REM Find Python 3.10 or fallback to default python
py -3.10 --version >nul 2>&1
if %ERRORLEVEL% equ 0 (
    set "PY_CMD=py -3.10"
) else (
    set "PY_CMD=python"
)

echo [1/4] Creating virtual environment (.venv)...
%PY_CMD% -m venv .venv
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to create .venv. Make sure Python 3.10 is installed!
    pause
    exit /b 1
)

echo [2/4] Upgrading pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/4] Installing PyTorch with NVIDIA CUDA (GPU) support...
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
if %ERRORLEVEL% neq 0 (
    echo [WARNING] CUDA install failed, falling back to default PyTorch...
)

echo [4/4] Installing remaining requirements...
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo.
echo =======================================================
echo Verifying GPU & Pipeline...
echo =======================================================
".venv\Scripts\python.exe" -c "import torch; print('PyTorch:', torch.__version__, '| CUDA Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

echo.
echo Setup complete! Double-click Run_Dashboard.bat to start.
pause
