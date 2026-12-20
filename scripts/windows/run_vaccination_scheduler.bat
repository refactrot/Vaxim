@echo off
setlocal EnableExtensions
cd /d "%~dp0..\.." || exit /b 1

REM Usage: run_vaccination_scheduler.bat "County Name" ST SITE_PLAN_K VAN_COUNT START_DATE [HORIZON_DAYS] [VAN_CAPACITY] [SERVICE_MINUTES]
if "%~3"=="" goto :usage

set "COUNTY=%~1"
set "STATE=%~2"
set "SITE_PLAN_K=%~3"
set "VAN_COUNT=%~4"
set "START_DATE=%~5"
set "HORIZON_DAYS=%~6"
set "VAN_CAPACITY=%~7"
set "SERVICE_MINUTES=%~8"
if "%VAN_COUNT%"=="" set "VAN_COUNT=5"
if "%START_DATE%"=="" (
  echo START_DATE is required. Supply the campaign date in YYYY-MM-DD format.
  goto :usage
)
if "%HORIZON_DAYS%"=="" set "HORIZON_DAYS=30"
if "%VAN_CAPACITY%"=="" set "VAN_CAPACITY=1000"
if "%SERVICE_MINUTES%"=="" set "SERVICE_MINUTES=120"

set "PYTHON=.venv\Scripts\python.exe"
set "COUNTY_KEY=%COUNTY: =_%"
set "WEEK_OUTPUT=output\%COUNTY_KEY%_%STATE%_week"
set "SITE_DEMAND=%WEEK_OUTPUT%\split_fleet\total_k%SITE_PLAN_K%\site_demand_estimates.csv"
set "DEPOTS=data\web\osm\%COUNTY_KEY%_%STATE%_healthcare_locations.csv"
set "ROAD_EDGES=data\web\osm\%COUNTY_KEY%_%STATE%_road_edges.csv"
set "MUA=data\web\hrsa\%COUNTY_KEY%_%STATE%_mua.geojson"
set "BOUNDARY=data\web\osm\%COUNTY_KEY%_%STATE%_boundary.json"
set "SCHEDULE=%WEEK_OUTPUT%\split_fleet\total_k%SITE_PLAN_K%\vaccination_route_schedule.json"
set "MAP=%WEEK_OUTPUT%\split_fleet\total_k%SITE_PLAN_K%\vaccination_route_map.html"

if not exist "%PYTHON%" (
  set "PYTHON=python"
  where python >nul 2>nul
  if errorlevel 1 (
    echo Python was not found. Install Python or create .venv\Scripts\python.exe.
    exit /b 1
  )
  echo Using system Python because .venv\Scripts\python.exe is not present.
)
if not exist "%SITE_DEMAND%" (
  echo Site-demand file not found: %SITE_DEMAND%
  exit /b 1
)
if not exist "%DEPOTS%" (
  echo Depot file not found: %DEPOTS%
  exit /b 1
)

echo.
echo [1/3] Downloading or reusing the county road-edge graph...
if not exist "%ROAD_EDGES%" (
  "%PYTHON%" -c "from vaxim import DatasetDownloader; import sys; print(DatasetDownloader('data').download_osm_road_edges(county=sys.argv[1], state=sys.argv[2]))" "%COUNTY%" "%STATE%"
  if errorlevel 1 goto :error
)

echo.
echo [2/3] Scheduling %VAN_COUNT% vans to serve the locations in the K=%SITE_PLAN_K% site plan across %HORIZON_DAYS% days...
REM The default Haversine estimate is fast. For slower A*-based road costs, run
REM vaxim.routing_cli directly with --road-edges and --road-speed-kph.
"%PYTHON%" -m vaxim.routing_cli --site-demand "%SITE_DEMAND%" --depots "%DEPOTS%" --max-depots 5 --solver-time-limit-seconds 0.02 --output "%SCHEDULE%" --start-date "%START_DATE%" --horizon-days %HORIZON_DAYS% --van-count %VAN_COUNT% --van-dose-capacity %VAN_CAPACITY% --daily-route-minutes 480 --service-minutes-per-visit %SERVICE_MINUTES%
if errorlevel 1 goto :error

echo.
echo [3/3] Generating the A-star route map...
"%PYTHON%" -c "from vaxim.visualization.route_maps import generate_vaccination_route_map; import sys; print(generate_vaccination_route_map(sys.argv[1], sys.argv[2], sys.argv[3], mua_geojson=sys.argv[4], county_boundary_json=sys.argv[5], output_path=sys.argv[6]))" "%SCHEDULE%" "%ROAD_EDGES%" "%DEPOTS%" "%MUA%" "%BOUNDARY%" "%MAP%"
if errorlevel 1 goto :error

echo.
echo Finished successfully.
echo Schedule: %SCHEDULE%
echo Map: %MAP%
exit /b 0

:usage
echo Usage: %~nx0 "County Name" ST SITE_PLAN_K VAN_COUNT START_DATE [HORIZON_DAYS] [VAN_CAPACITY] [SERVICE_MINUTES]
echo SITE_PLAN_K selects the previously optimized location plan; it is not the fleet size.
echo VAN_COUNT is the number of vans to schedule and defaults to 5.
echo Example: %~nx0 "Hinds County" MS 16 5 2026-09-01 30 1000 120
exit /b 2

:error
echo.
echo Scheduler stopped because a required input or download step failed.
exit /b 1
