@echo off
setlocal
cd /d "%~dp0..\.." || exit /b 1
if "%~2"=="" goto :usage
set "REQUEST_JSON=%~1"
set "ROAD_EDGES_CSV=%~2"
set "DAYS=%~3"
set "AGENTS=%~4"
if not defined DAYS set "DAYS=7"
if not defined AGENTS set "AGENTS=1000"
set "PYTHON=.venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo Python environment not found: "%PYTHON%"
  exit /b 1
)
if not exist "%REQUEST_JSON%" (
  echo Request JSON not found: "%REQUEST_JSON%"
  exit /b 1
)
if not exist "%ROAD_EDGES_CSV%" (
  echo Road-edge CSV not found: "%ROAD_EDGES_CSV%"
  exit /b 1
)
"%PYTHON%" -m vaxim.abm.integrated_vaccination "%REQUEST_JSON%" --road-edges "%ROAD_EDGES_CSV%" --integrated-days %DAYS% --integrated-agents %AGENTS%
if errorlevel 1 exit /b 1
echo Finished. Serve the output directory printed above over HTTP to view its maps.
exit /b 0

:usage
echo Usage: %~nx0 REQUEST_JSON ROAD_EDGES_CSV [DAYS] [DISPLAY_AGENTS]
exit /b 2
