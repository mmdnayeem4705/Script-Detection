@echo off
REM ============================================================================
REM HYBRID MODEL - INSTALLATION & SETUP SCRIPT (Windows)
REM ============================================================================
REM This script installs all required dependencies for the hybrid model

echo.
echo ============================================================================
echo HYBRID MODEL - DEPENDENCY INSTALLATION
echo ============================================================================
echo.

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8+ from https://www.python.org/
    pause
    exit /b 1
)

echo [1/3] Checking Python installation...
for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VERSION=%%i
echo ✓ Python %PYTHON_VERSION% found

echo.
echo [2/3] Upgrading pip...
python -m pip install --upgrade pip setuptools wheel >nul 2>&1
if errorlevel 1 (
    echo WARNING: Could not upgrade pip, continuing anyway...
) else (
    echo ✓ pip upgraded
)

echo.
echo [3/3] Installing required packages...
echo This may take 5-10 minutes...
echo.

REM Install all requirements
python -m pip install -r requirements_hybrid.txt

if errorlevel 1 (
    echo.
    echo ERROR: Installation failed!
    echo.
    echo Troubleshooting steps:
    echo 1. Make sure you have internet connection
    echo 2. Try running as Administrator
    echo 3. Check your Python installation
    echo.
    pause
    exit /b 1
)

echo.
echo ============================================================================
echo INSTALLATION COMPLETE!
echo ============================================================================
echo.
echo Next steps:
echo 1. Train the model:
echo    python train_hybrid_model.py
echo.
echo 2. Test with demo:
echo    python use_hybrid_model.py demo
echo.
echo 3. Or start web interface:
echo    python app_hybrid.py
echo.
echo For more information, see: START_HERE.md
echo.

pause
