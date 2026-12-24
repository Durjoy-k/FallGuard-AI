@echo off
title Human Fall Detection Dashboard
echo =======================================================
echo Starting Human Fall Detection Dashboard...
echo =======================================================

set "SCRIPT_DIR=%~dp0"
if exist "%SCRIPT_DIR%Human-Falling-Detect-Tracks-master\App.py" (
    cd /d "%SCRIPT_DIR%Human-Falling-Detect-Tracks-master"
    set "PYTHON_EXE=%SCRIPT_DIR%.venv\Scripts\python.exe"
) else (
    cd /d "%SCRIPT_DIR%"
    set "PYTHON_EXE=%SCRIPT_DIR%..\.venv\Scripts\python.exe"
)

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment Python not found at: %PYTHON_EXE%
    echo Please ensure the .venv folder is present.
    pause
    exit /b 1
)

echo Python:  %PYTHON_EXE%
echo Folder:  %CD%
echo.
echo Launching Dark Command-Center Dashboard...
"%PYTHON_EXE%" dashboard_server.py --open

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Application exited with code %ERRORLEVEL%.
    pause
)
