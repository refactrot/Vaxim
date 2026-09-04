@echo off
setlocal EnableExtensions
cd /d "%~dp0"

REM Usage: run_epsilon_triangle_frontier.bat "County Name" ST [K_MIN] [K_MAX] [ROUTINE_COVERAGE] [MUA_COVERAGE] [MIN_VAN_SEPARATION_KM]
if "%~1"=="" goto :usage
if "%~2"=="" goto :usage

set "COUNTY=%~1"
set "STATE=%~2"
set "K_MIN=%~3"
set "K_MAX=%~4"
set "ROUTINE_COVERAGE=%~5"
set "MUA_COVERAGE=%~6"
set "MIN_VAN_SEPARATION_KM=%~7"
if "%K_MIN%"=="" set "K_MIN=1"
if "%K_MAX%"=="" set "K_MAX=6"
if "%ROUTINE_COVERAGE%"=="" set "ROUTINE_COVERAGE=0.99"
if "%MUA_COVERAGE%"=="" set "MUA_COVERAGE=0.95"
if "%MIN_VAN_SEPARATION_KM%"=="" set "MIN_VAN_SEPARATION_KM=0"

set "PYTHON=.venv\Scripts\python.exe"
set "COUNTY_KEY=%COUNTY: =_%"
set "WEEK_OUTPUT=output\%COUNTY_KEY%_%STATE%_week"
set "POPULATION_CSV=data\%COUNTY_KEY%_%STATE%_synthetic_population.csv"
set "POI_CSV=data\web\mobility\%COUNTY_KEY%_%STATE%_pois.csv"
set "TRIP_LEGS=%WEEK_OUTPUT%\weekly_trip_legs.csv"
set "SPLIT_OUTPUT=%WEEK_OUTPUT%\split_triangle"
set "FRONTIER_CSV=%SPLIT_OUTPUT%\split_triangle.csv"
set "HEALTHCARE_CSV=data\web\osm\%COUNTY_KEY%_%STATE%_healthcare_locations.csv"
set "MUA_GEOJSON=data\web\hrsa\%COUNTY_KEY%_%STATE%_mua.geojson"
set "COUNTY_BOUNDARY=data\web\osm\%COUNTY_KEY%_%STATE%_boundary.json"
set "TRIANGLE_MAP=%SPLIT_OUTPUT%\split_triangle_triangle_map.html"

if not exist "%PYTHON%" (
  echo Python environment not found: %PYTHON%
  exit /b 1
)
if not exist "%POPULATION_CSV%" (
  echo Synthetic population was not found: %POPULATION_CSV%
  exit /b 1
)
if not exist "%POI_CSV%" (
  echo POI catalog was not found: %POI_CSV%
  exit /b 1
)
if not exist "%TRIP_LEGS%" (
  echo Weekly trip legs were not found: %TRIP_LEGS%
  echo Run the weekly mobility assignment before this frontier workflow.
  exit /b 1
)

echo.
echo [1/2] Creating the ten split-fleet barycentric location plans...
"%PYTHON%" -m vaxim.deployment.dual_optimizer --split-triangle-frontier --county "%COUNTY%" --state "%STATE%" --trip-legs "%TRIP_LEGS%" --pois "%POI_CSV%" --population "%POPULATION_CSV%" --output-dir "%SPLIT_OUTPUT%" --k-min %K_MIN% --k-max %K_MAX% --routine-coverage-target %ROUTINE_COVERAGE% --mua-coverage-target %MUA_COVERAGE% --min-van-separation-km %MIN_VAN_SEPARATION_KM% --time-limit-seconds 30
if errorlevel 1 goto :error

echo.
echo [2/2] Creating the snapping barycentric split-fleet map HTML...
"%PYTHON%" -c "from vaxim.deployment.visualizations import generate_epsilon_triangle_map; import sys; print(generate_epsilon_triangle_map(sys.argv[1], sys.argv[2], mua_geojson=sys.argv[3], county_boundary_json=sys.argv[4], output_path=sys.argv[5]))" "%FRONTIER_CSV%" "%HEALTHCARE_CSV%" "%MUA_GEOJSON%" "%COUNTY_BOUNDARY%" "%TRIANGLE_MAP%"
if errorlevel 1 goto :error

echo.
echo Finished successfully.
echo Frontier CSV: %FRONTIER_CSV%
echo Barycentric map: %TRIANGLE_MAP%
exit /b 0

:usage
echo Usage: %~nx0 "County Name" ST [K_MIN] [K_MAX] [ROUTINE_COVERAGE] [MUA_COVERAGE] [MIN_VAN_SEPARATION_KM]
echo Example: %~nx0 "Hinds County" MS 1 6 0.99 0.95 0
exit /b 2

:error
echo.
echo Split-fleet triangle workflow stopped because a required step failed.
exit /b 1
