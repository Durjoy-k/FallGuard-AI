@echo off
title Human Fall Detection - Live Webcam CLI
echo =======================================================
echo Starting Human Fall Detection on Live Webcam...
echo (Press 'q' inside the video window to quit)
echo =======================================================

cd /d "%~dp0"

if exist "Human-Falling-Detect-Tracks-master\main.py" (
    cd /d "%~dp0Human-Falling-Detect-Tracks-master"
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
) else (
    set "PYTHON_EXE=%~dp0..\.venv\Scripts\python.exe"
)

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment Python not found at: %PYTHON_EXE%
    pause
    exit /b 1
)

"%PYTHON_EXE%" main.py --camera 0

if %ERRORLEVEL% neq 0 (
    echo.
    echo Exited with error.
    pause
)
