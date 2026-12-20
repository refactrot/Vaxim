@echo off
setlocal

cd /d "%~dp0..\.." || exit /b 1
if "%~4"=="" goto :usage
set "POPULATION_CSV=%~1"
set "POI_CSV=%~2"
set "ROAD_EDGES_CSV=%~3"
set "OUTPUT_DIR=%~4"
set "SIMULATION_DAYS=%~5"
if not defined SIMULATION_DAYS set "SIMULATION_DAYS=7"
set "CONFIG_YAML=%~6"
set "POPULATION_LIMIT=%~7"
set "VIEWER_MAX_AGENTS=1000"
set "TRACE_AGENT_COUNT=1000"
set "SEED=42"
set "PYTHON=.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Python environment not found: %PYTHON%
  exit /b 1
)
if not exist "%POPULATION_CSV%" (
  echo Synthetic population CSV not found: %POPULATION_CSV%
  exit /b 1
)
if not exist "%POI_CSV%" (
  echo Mobility POI catalog not found: %POI_CSV%
  exit /b 1
)
if not exist "%ROAD_EDGES_CSV%" (
  echo Road-edge CSV not found: %ROAD_EDGES_CSV%
  exit /b 1
)
if defined CONFIG_YAML if not exist "%CONFIG_YAML%" (
  echo ABM config YAML not found: %CONFIG_YAML%
  exit /b 1
)

set "CONFIG_ARG="
if defined CONFIG_YAML set CONFIG_ARG=--config "%CONFIG_YAML%"
set "LIMIT_ARG="
if defined POPULATION_LIMIT set "LIMIT_ARG=--population-limit %POPULATION_LIMIT%"

echo.
echo [1/2] Running need-based ABM...
"%PYTHON%" -m vaxim.abm.runner "%POPULATION_CSV%" "%POI_CSV%" --output "%OUTPUT_DIR%" --days %SIMULATION_DAYS% --trace-agent-count %TRACE_AGENT_COUNT% --seed %SEED% %CONFIG_ARG% %LIMIT_ARG%
if errorlevel 1 exit /b 1

echo.
echo [2/2] Routing display agents and rendering WebGL viewer...
"%PYTHON%" -m vaxim.abm.visualization "%OUTPUT_DIR%\need_agent_ticks.csv" "%ROAD_EDGES_CSV%" --population "%POPULATION_CSV%" --seird "%OUTPUT_DIR%\need_seird_counts.csv" --output "%OUTPUT_DIR%\need_webgl.html" --max-agents %VIEWER_MAX_AGENTS% --seed %SEED%
if errorlevel 1 exit /b 1

echo.
echo Finished. Serve this directory over HTTP, then open need_webgl.html:
echo %OUTPUT_DIR%
echo For example: "%PYTHON%" -m http.server --directory "%OUTPUT_DIR%"

exit /b 0

:usage
echo Usage: %~nx0 POPULATION_CSV POI_CSV ROAD_EDGES_CSV OUTPUT_DIR [DAYS] [CONFIG_YAML] [POPULATION_LIMIT]
exit /b 2
