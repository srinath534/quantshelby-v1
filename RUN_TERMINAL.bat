@echo off
title QuantShelby Institutional NSE Terminal v4.0
cd /d "%~dp0"
echo ============================================================
echo   QUANTSHELBY INSTITUTIONAL NSE TERMINAL v4.0 (Clean Build)
echo ============================================================
set "PYCMD="
where python >nul 2>&1 && set "PYCMD=python"
if "%PYCMD%"=="" ( where py >nul 2>&1 && set "PYCMD=py -3" )
if "%PYCMD%"=="" ( echo [ERROR] Python 3.10+ not found. & pause & exit /b 1 )

%PYCMD% -c "import fastapi, uvicorn, requests, pandas, numpy, scipy, sklearn" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    %PYCMD% -m pip install -r requirements.txt
)
echo Starting QuantShelby v4.0 FastAPI + C++17 OpenMP Engine...
%PYCMD% server.py
pause
