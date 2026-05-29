@echo off
REM ============================================================
REM RAG Application — Windows setup script
REM Creates folders, virtualenv, installs deps, prepares .env
REM ============================================================

setlocal enabledelayedexpansion
cd /d "%~dp0\.."

echo.
echo === [1/5] Creating folder structure ===
for %%D in (
    backend
    backend\api
    backend\api\routes
    backend\core
    backend\services
    backend\models
    frontend
    data
    data\raw
    data\processed
    vectordb
    tests
    scripts
) do (
    if not exist "%%D" mkdir "%%D"
)

REM Touch placeholder files so empty dirs persist
if not exist "data\processed\.gitkeep" type nul > "data\processed\.gitkeep"
if not exist "vectordb\.gitkeep"        type nul > "vectordb\.gitkeep"

echo.
echo === [2/5] Creating virtual environment (.venv) ===
if not exist ".venv" (
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create venv. Ensure Python 3.10+ is installed.
        exit /b 1
    )
)

echo.
echo === [3/5] Activating venv and upgrading pip ===
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip

echo.
echo === [4/5] Installing requirements ===
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] pip install failed.
    exit /b 1
)

echo.
echo === [5/5] Preparing .env ===
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo Created .env from .env.example — edit it and add your API keys.
) else (
    echo .env already exists — leaving it untouched.
)

echo.
echo ============================================================
echo  SUCCESS! RAG app is ready.
echo ------------------------------------------------------------
echo  Activate venv:   .venv\Scripts\activate
echo  Start API:       uvicorn backend.api.main:app --reload
echo  Start frontend:  streamlit run frontend/app.py
echo  Run tests:       pytest -q
echo ============================================================
endlocal
