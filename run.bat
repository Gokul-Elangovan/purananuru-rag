@echo off
setlocal enabledelayedexpansion

title Purananuru RAG Launcher
echo ======================================================================
echo 📜 PURANANURU RAG — ONE-CLICK LAUNCHER
echo ======================================================================

:: 1. Check Python
where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo.
    echo ❌ Python is not installed or not in PATH!
    echo.
    echo 👉 Please install Python 3.10+ from:
    echo    https://www.python.org/downloads/
    echo    (Be sure to check "Add python.exe to PATH" during installation)
    echo.
    pause
    exit /b 1
)

:: 2. Check or create virtual environment
if not exist "backend\.venv\Scripts\python.exe" (
    echo.
    echo [1/3] Creating Python virtual environment...
    python -m venv backend\.venv
    if %ERRORLEVEL% neq 0 (
        echo ❌ Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo ✅ Virtual environment created.
    
    echo.
    echo [2/3] Installing required libraries (this may take 1-2 minutes)...
    backend\.venv\Scripts\python.exe -m pip install --upgrade pip
    backend\.venv\Scripts\pip.exe install -r backend\requirements.txt
    if %ERRORLEVEL% neq 0 (
        echo ❌ Failed to install dependencies.
        pause
        exit /b 1
    )
    echo ✅ Libraries installed successfully.
) else (
    echo ✅ Python environment detected.
)

:: 3. Run master setup (Docker check, migrations, data ingestion, vector loading)
echo.
echo [3/3] Running database and vector setup...
backend\.venv\Scripts\python.exe setup.py

if %ERRORLEVEL% neq 0 (
    echo.
    echo ⚠️ Setup encountered an issue. See instructions above.
    pause
    exit /b 1
)

:: 4. Start the Application
echo.
echo 🚀 Launching Purananuru RAG web application...
echo 👉 Open in your browser: http://127.0.0.1:7861
echo.
backend\.venv\Scripts\python.exe app.py

pause
