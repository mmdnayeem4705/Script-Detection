@echo off
REM ============================================================================
REM HYBRID MODEL - Menu Runner
REM ============================================================================
REM This script activates the virtual environment and runs the hybrid model

REM Get the directory
setlocal enabledelayedexpansion
set SCRIPT_DIR=%~dp0

REM Check if virtual environment exists
if not exist "%SCRIPT_DIR%.venv" (
    echo ERROR: Virtual environment not found at %SCRIPT_DIR%.venv
    echo.
    echo Please run: install.py
    echo.
    pause
    exit /b 1
)

REM Activate virtual environment
call "%SCRIPT_DIR%.venv\Scripts\activate.bat"

REM Show menu
:menu
cls
echo.
echo ============================================================================
echo HYBRID MODEL - Quick Menu
echo ============================================================================
echo.
echo 1. Train the model (30-60 minutes)
echo 2. Run demo tests (2-5 minutes)
echo 3. Start interactive mode
echo 4. Run web interface (opens at http://localhost:5000)
echo 5. Run examples
echo 6. Check installation
echo 0. Exit
echo.

set /p choice="Enter choice (0-6): "

if "%choice%"=="1" (
    cls
    echo.
    echo [TRAINING] Starting model training...
    echo This will take 30-60 minutes depending on dataset size
    echo.
    python train_hybrid_model.py
    pause
    goto menu
)

if "%choice%"=="2" (
    cls
    echo.
    echo [DEMO] Running demonstrations...
    echo.
    python use_hybrid_model.py demo
    pause
    goto menu
)

if "%choice%"=="3" (
    cls
    echo.
    echo [INTERACTIVE] Starting interactive mode...
    echo.
    python use_hybrid_model.py interactive
    pause
    goto menu
)

if "%choice%"=="4" (
    cls
    echo.
    echo [WEB] Starting Flask server...
    echo Server will be available at: http://localhost:5000
    echo Press CTRL+C to stop the server
    echo.
    python app_hybrid.py
    goto menu
)

if "%choice%"=="5" (
    cls
    echo.
    echo [EXAMPLES] Running examples...
    echo.
    python examples_hybrid_model.py
    pause
    goto menu
)

if "%choice%"=="6" (
    cls
    echo.
    echo [DIAGNOSTIC] Checking installation...
    echo.
    python diagnose.py
    pause
    goto menu
)

if "%choice%"=="0" (
    echo.
    echo Goodbye!
    exit /b 0
)

echo Invalid choice. Please try again.
goto menu
