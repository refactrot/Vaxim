@echo off
setlocal

REM ---- Edit this scenario section ------------------------------------------------
set "POPULATION_CSV=data\Hinds_County_MS_synthetic_population.csv"
set "POI_CSV=data\web\mobility\Hinds_County_MS_pois.csv"
set "ROAD_EDGES_CSV=data\web\osm\Hinds_County_MS_road_edges.csv"
set "OUTPUT_DIR=output\Hinds_County_MS_need_abm"
set "CONFIG_YAML="
set "SIMULATION_DAYS=7"
set "POPULATION_LIMIT="
set "VIEWER_MAX_AGENTS=1000"
set "TRACE_AGENT_COUNT=1000"
set "SEED=42"
set "PYTHON=.venv\Scripts\python.exe"
REM -------------------------------------------------------------------------------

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
if defined CONFIG_YAML set "CONFIG_ARG=--config %CONFIG_YAML%"
set "LIMIT_ARG="
if defined POPULATION_LIMIT set "LIMIT_ARG=--population-limit %POPULATION_LIMIT%"

echo.
echo [1/2] Running need-based ABM...
%PYTHON% -m vaxim.abm.runner "%POPULATION_CSV%" "%POI_CSV%" --output "%OUTPUT_DIR%" --days %SIMULATION_DAYS% --trace-agent-count %TRACE_AGENT_COUNT% --seed %SEED% %CONFIG_ARG% %LIMIT_ARG%
if errorlevel 1 exit /b 1

echo.
echo [2/2] Routing display agents and rendering WebGL viewer...
%PYTHON% -m vaxim.abm.visualization "%OUTPUT_DIR%\need_agent_ticks.csv" "%ROAD_EDGES_CSV%" --population "%POPULATION_CSV%" --seird "%OUTPUT_DIR%\need_seird_counts.csv" --output "%OUTPUT_DIR%\need_webgl.html" --max-agents %VIEWER_MAX_AGENTS% --seed %SEED%
if errorlevel 1 exit /b 1

echo.
echo Finished. Serve this directory over HTTP, then open need_webgl.html:
echo %OUTPUT_DIR%
echo For example: %PYTHON% -m http.server --directory "%OUTPUT_DIR%"

endlocal
