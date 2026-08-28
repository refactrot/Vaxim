@echo off
setlocal EnableExtensions
cd /d "%~dp0"

REM Usage: run_full_mobile_van_pipeline.bat "County Name" ST [K_MIN] [K_MAX] [COVERAGE_TARGET] [POPULATION_SIZE]
if "%~1"=="" goto :usage
if "%~2"=="" goto :usage

set "COUNTY=%~1"
set "STATE=%~2"
set "K_MIN=%~3"
set "K_MAX=%~4"
set "COVERAGE_TARGET=%~5"
set "POPULATION_SIZE=%~6"
if "%K_MIN%"=="" set "K_MIN=1"
if "%K_MAX%"=="" set "K_MAX=6"
if "%COVERAGE_TARGET%"=="" set "COVERAGE_TARGET=0.95"
set "MAX_DISTANCE_PAIRS=10000000"
set "CLUSTER_RADIUS_KM=0.25"
set "SOLVER_TIME_LIMIT_SECONDS=30"

set "PYTHON=.venv\Scripts\python.exe"
set "COUNTY_KEY=%COUNTY: =_%"
set "NHTS_KEY=%COUNTY_KEY%_%STATE%"
set "POPULATION_CSV=data\%COUNTY_KEY%_%STATE%_synthetic_population.csv"
set "WEEK_OUTPUT=output\%COUNTY_KEY%_%STATE%_week"
set "POI_CSV=data\web\mobility\%COUNTY_KEY%_%STATE%_pois.csv"
set "NHTS_PERSONS=data\web\nhts\2017\%NHTS_KEY%\perpub.csv"
set "NHTS_TRIPS=data\web\nhts\2017\%NHTS_KEY%\trippub.csv"
set "FRONTIER_CSV=%WEEK_OUTPUT%\mobile_van_pareto_frontier.csv"
set "HEALTHCARE_CSV=data\web\osm\%COUNTY_KEY%_%STATE%_healthcare_locations.csv"

if not exist "%PYTHON%" (
  echo Python environment not found: %PYTHON%
  exit /b 1
)

echo.
echo [1/7] Downloading or reusing population-generation inputs for %COUNTY%, %STATE%...
"%PYTHON%" -c "from vaxim.preprocessing.data_downloader import DatasetDownloader; import sys; print(DatasetDownloader('data').download_census_tract_geometries(county=sys.argv[1], state=sys.argv[2]))" "%COUNTY%" "%STATE%"
if errorlevel 1 goto :error

echo.
echo [2/7] Generating the synthetic population...
if defined POPULATION_SIZE (
  echo Limiting synthetic population to %POPULATION_SIZE% agents.
  set "POPULATION_ARG=--population %POPULATION_SIZE%"
) else (
  set "POPULATION_ARG="
)
"%PYTHON%" tests\pop_gen.py --county "%COUNTY%" --state "%STATE%" --output "%POPULATION_CSV%" %POPULATION_ARG%
if errorlevel 1 goto :error

echo.
echo [3/7] Resolving the NHTS geography and weekly mobility inputs...
set "CBSA="
set "CBSA_FILE=%TEMP%\vaxim_cbsa_%RANDOM%_%RANDOM%.txt"
"%PYTHON%" -c "from vaxim.mobility import resolve_cbsa; import sys; print(resolve_cbsa(sys.argv[1], sys.argv[2]))" "%COUNTY%" "%STATE%" > "%CBSA_FILE%"
if errorlevel 1 (
  if exist "%CBSA_FILE%" del "%CBSA_FILE%"
  goto :error
)
set /p "CBSA=" < "%CBSA_FILE%"
del "%CBSA_FILE%"
if not defined CBSA (
  echo Could not resolve an NHTS CBSA.
  goto :error
)
echo Using NHTS CBSA: %CBSA%
"%PYTHON%" -c "from vaxim.preprocessing.data_downloader import DatasetDownloader; import sys; print(DatasetDownloader('data').download_weekly_mobility_inputs(county=sys.argv[1], state=sys.argv[2]))" "%COUNTY%" "%STATE%"
if errorlevel 1 goto :error

echo.
echo [4/7] Assigning seven-day trip chains to the synthetic population...
"%PYTHON%" -m vaxim.mobility.weekly_trip_assignment "%POPULATION_CSV%" "%POI_CSV%" --nhts-persons "%NHTS_PERSONS%" --nhts-trips "%NHTS_TRIPS%" --cbsa "%CBSA%" --output "%WEEK_OUTPUT%"
if errorlevel 1 goto :error

echo.
echo [5/7] Generating the NHTS mobility validation figure...
"%PYTHON%" -c "from vaxim.deployment.visualizations import generate_nhts_mobility_validation; import sys; print(generate_nhts_mobility_validation(sys.argv[1], nhts_persons_csv=sys.argv[2], nhts_trips_csv=sys.argv[3], cbsa=sys.argv[4]))" "%WEEK_OUTPUT%\weekly_trip_chains.csv" "%NHTS_PERSONS%" "%NHTS_TRIPS%" "%CBSA%"
if errorlevel 1 goto :error

echo.
echo [6/7] Running the routine-path mobile-van optimizer...
"%PYTHON%" -m vaxim.deployment.optimizer --county "%COUNTY%" --state "%STATE%" --trip-legs "%WEEK_OUTPUT%\weekly_trip_legs.csv" --pois "%POI_CSV%" --output "%FRONTIER_CSV%" --k-min %K_MIN% --k-max %K_MAX% --coverage-target %COVERAGE_TARGET% --max-distance-pairs %MAX_DISTANCE_PAIRS% --disable-clustering --time-limit-seconds %SOLVER_TIME_LIMIT_SECONDS%
if errorlevel 1 goto :error

echo.
echo [7/7] Writing the Pareto-frontier chart, individual maps, and slider map...
"%PYTHON%" -c "from vaxim.deployment.visualizations import generate_optimizer_visualizations; import sys; print(generate_optimizer_visualizations(sys.argv[1], sys.argv[2]))" "%FRONTIER_CSV%" "%HEALTHCARE_CSV%"
if errorlevel 1 goto :error

echo.
echo Finished successfully.
echo Population: %POPULATION_CSV%
echo Weekly mobility: %WEEK_OUTPUT%
echo Optimizer frontier: %FRONTIER_CSV%
exit /b 0

:usage
echo Usage: %~nx0 "County Name" ST [K_MIN] [K_MAX] [COVERAGE_TARGET] [POPULATION_SIZE]
echo Example: %~nx0 "Cook County" IL 1 6 0.95 10000
exit /b 2

:error
echo.
echo Pipeline stopped because a step failed. Fix the reported error and rerun the same command; downloaded inputs are cached.
exit /b 1
