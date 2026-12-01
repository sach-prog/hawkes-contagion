@echo off
REM Double-click this file to start the bank contagion app.
REM The first run sets everything up (a few minutes); later runs start in seconds.
cd /d "%~dp0"
title Bank contagion app

set "PY=python"
%PY% -c "import sys" >nul 2>nul
if errorlevel 1 (
    set "PY=py"
    py -c "import sys" >nul 2>nul
    if errorlevel 1 goto nopython
)

if not exist ".venv\Scripts\python.exe" (
    %PY% -m venv .venv || goto fail
)
REM install packages if they are missing (first run, or an earlier setup was interrupted)
".venv\Scripts\python.exe" -c "import streamlit, numba, networkx, yfinance" >nul 2>nul
if errorlevel 1 (
    echo.
    echo First-time setup: installing what the app needs. This takes a few minutes...
    echo.
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
)

REM skip Streamlit's one-time email question
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    mkdir "%USERPROFILE%\.streamlit" >nul 2>nul
    (echo [general]& echo email = "") > "%USERPROFILE%\.streamlit\credentials.toml"
)

echo.
echo Starting the app. Your browser will open in a moment.
echo Keep this window open while you use the app. Close it to stop the app.
echo.
".venv\Scripts\python.exe" -m streamlit run app.py
pause
exit /b

:nopython
echo.
echo Python is not installed (or not on PATH).
echo 1. Go to https://www.python.org/downloads and install Python.
echo 2. On the first installer screen, tick "Add python.exe to PATH".
echo 3. Then double-click this file again.
echo.
pause
exit /b

:fail
echo.
echo Setup failed. Take a screenshot of this window and send it to Claude.
if exist ".venv" rmdir /s /q ".venv"
pause
