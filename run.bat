@echo off
setlocal
title FlowCut
pushd "%~dp0"

rem ---- already running? just open the page -------------------------------
netstat -ano | findstr /r /c:"TCP.*:8000 .*LISTENING" >nul 2>nul
if not errorlevel 1 (
  echo [FlowCut] Already running - opening http://127.0.0.1:8000
  start "" http://127.0.0.1:8000
  rem ping rather than timeout: timeout.exe fails when stdin is redirected
  ping -n 4 127.0.0.1 >nul 2>nul
  popd
  exit /b 0
)

rem ---- is this checkout installed? ---------------------------------------
if not exist ".venv\Scripts\activate.bat" goto :no_venv
call ".venv\Scripts\activate.bat"
where flowcut >nul 2>nul
if errorlevel 1 goto :no_package

rem ---- run ---------------------------------------------------------------
echo.
echo   FlowCut  -  long video in, YouTube Short out
echo   UI:    http://127.0.0.1:8000   (opens by itself)
echo   Stop:  Ctrl+C in this window
echo.
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 60;$i++){try{if((Invoke-WebRequest -UseBasicParsing http://127.0.0.1:8000/api/health -TimeoutSec 1).StatusCode -eq 200){break}}catch{}; Start-Sleep -Milliseconds 500}; Start-Process 'http://127.0.0.1:8000'"
flowcut serve --port 8000
echo.
echo [FlowCut] server stopped.
popd
pause
exit /b 0

:no_venv
echo.
echo [FlowCut] No virtual environment in this folder.
echo [FlowCut] Create it once, in this folder:
echo     python -m venv .venv
echo     .venv\Scripts\activate
echo     pip install -e ".[api]"
echo.
popd
pause
exit /b 1

:no_package
echo.
echo [FlowCut] The venv exists but the "flowcut" command is missing from it.
echo [FlowCut] Install the project into it:
echo     .venv\Scripts\activate
echo     pip install -e ".[api]"
echo.
popd
pause
exit /b 1
