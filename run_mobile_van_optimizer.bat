@echo off
setlocal EnableExtensions

REM Run this after run_weekly_mobility.bat has produced weekly_trip_legs.csv.
set "COUNTY=Hettinger County"
set "STATE=ND"
set "WEEK_OUTPUT=output\Hettinger_County_ND_week"
set "POI_CSV=data\web\mobility\Hettinger_County_ND_pois.csv"
set "K_MIN=1"
set "K_MAX=6"
set "COVERAGE_TARGET=0.95"
set "MAX_DISTANCE_PAIRS=10000000"
set "CLUSTER_RADIUS_KM=0.25"
set "MAP_ROW=1"
set "PYTHON=.venv\Scripts\python.exe"
set "FRONTIER_CSV=%WEEK_OUTPUT%\mobile_van_pareto_frontier.csv"

if not exist "%PYTHON%" (
  echo Python environment not found: %PYTHON%
  exit /b 1
)
if not exist "%WEEK_OUTPUT%\weekly_trip_legs.csv" (
  echo Weekly trip legs not found: %WEEK_OUTPUT%\weekly_trip_legs.csv
  echo Run run_weekly_mobility.bat first, then rerun this file.
  exit /b 1
)
if not exist "%POI_CSV%" (
  echo POI catalog not found: %POI_CSV%
  exit /b 1
)

echo.
echo [1/2] Downloading or reusing parking and healthcare locations; solving the van frontier...
"%PYTHON%" -m vaxim.deployment.optimizer --county "%COUNTY%" --state "%STATE%" --trip-legs "%WEEK_OUTPUT%\weekly_trip_legs.csv" --pois "%POI_CSV%" --output "%FRONTIER_CSV%" --k-min %K_MIN% --k-max %K_MAX% --coverage-target %COVERAGE_TARGET% --max-distance-pairs %MAX_DISTANCE_PAIRS% --cluster-radius-km %CLUSTER_RADIUS_KM%
if errorlevel 1 exit /b 1

set "COUNTY_KEY=%COUNTY: =_%"
set "HEALTHCARE_CSV=data\web\osm\%COUNTY_KEY%_%STATE%_healthcare_locations.csv"

echo.
echo [2/2] Writing the map for optimizer CSV row %MAP_ROW%...
"%PYTHON%" -c "from vaxim.deployment.visualizations import generate_optimizer_map; import sys; print(generate_optimizer_map(sys.argv[1], sys.argv[2], row_number=int(sys.argv[3])))" "%FRONTIER_CSV%" "%HEALTHCARE_CSV%" "%MAP_ROW%"
if errorlevel 1 exit /b 1

echo.
echo Finished. Frontier CSV: %FRONTIER_CSV%
endlocal
