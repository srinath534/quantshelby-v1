@echo off
title QuantShelby Institutional NSE Terminal v2.0
cd /d "%~dp0"

echo ============================================================
echo   QUANTSHELBY INSTITUTIONAL NSE TERMINAL v2.0 (Zero-Streamlit)
echo ============================================================
echo.

set "PYCMD="
where python >nul 2>&1 && set "PYCMD=python"
if "%PYCMD%"=="" (
    where py >nul 2>&1 && set "PYCMD=py -3"
)
if "%PYCMD%"=="" (
    echo [ERROR] Python 3.10+ not found in PATH. Install Python and retry.
    pause
    exit /b 1
)

echo [1/2] Checking Python dependencies...
%PYCMD% -c "import fastapi, uvicorn, curl_cffi, pandas, numpy, bs4" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages...
    %PYCMD% -m pip install -r requirements.txt
)

echo [2/2] Starting QuantShelby FastAPI + WebSocket Engine (Browser opens automatically)...
%PYCMD% server.py
pause
