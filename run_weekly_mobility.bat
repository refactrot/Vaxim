set "COUNTY=Hettinger County"
set "STATE=ND"
set "POPULATION_CSV=data\Hettinger_County_ND_synthetic_population.csv"
set "OUTPUT_DIR=output\Hettinger_County_ND_week"
set "POPULATION_LIMIT="
set "PYTHON=.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
  echo Python environment not found: %PYTHON%
  exit /b 1
)
if not exist "%POPULATION_CSV%" (
  echo Synthetic population CSV not found: %POPULATION_CSV%
  exit /b 1
)

echo.
echo [1/4] Resolving the NHTS geography for %COUNTY%, %STATE%...
REM Resolve the county's CBSA automatically; XXXXX is the national NHTS fallback.
set "CBSA="
set "CBSA_FILE=%TEMP%\vaxim_cbsa_%RANDOM%_%RANDOM%.txt"
"%PYTHON%" -c "from vaxim.mobility import resolve_cbsa; import sys; print(resolve_cbsa(sys.argv[1], sys.argv[2]))" "%COUNTY%" "%STATE%" > "%CBSA_FILE%"
if errorlevel 1 (
  if exist "%CBSA_FILE%" del "%CBSA_FILE%"
  exit /b 1
)
set /p "CBSA=" < "%CBSA_FILE%"
del "%CBSA_FILE%"
if not defined CBSA (
  echo Could not resolve a CBSA for %COUNTY%, %STATE%.
  exit /b 1
)
echo Using NHTS CBSA: %CBSA%

echo.
echo [2/4] Downloading or reusing NHTS and real OSM activity locations...
REM This downloads/reuses national 2017 NHTS and county OSM POIs.
%PYTHON% -c "from vaxim.preprocessing.data_downloader import DatasetDownloader; import sys; print(DatasetDownloader('data').download_weekly_mobility_inputs(county=sys.argv[1], state=sys.argv[2]))" "%COUNTY%" "%STATE%"
if errorlevel 1 exit /b 1

REM The downloader's county/state cache convention: spaces become underscores.
set "MOBILITY_KEY=%COUNTY: =_%"
set "MOBILITY_KEY=%MOBILITY_KEY%_%STATE%"
set "POI_CSV=data\web\mobility\%MOBILITY_KEY%_pois.csv"
set "NHTS_PERSONS=data\web\nhts\2017\%MOBILITY_KEY%\perpub.csv"
set "NHTS_TRIPS=data\web\nhts\2017\%MOBILITY_KEY%\trippub.csv"

if defined POPULATION_LIMIT (
  set "LIMIT_ARG=--population-limit %POPULATION_LIMIT%"
) else (
  set "LIMIT_ARG="
)

echo.
echo [3/4] Assigning seven days of trip chains to the synthetic population...
%PYTHON% -m vaxim.mobility.weekly_trip_assignment "%POPULATION_CSV%" "%POI_CSV%" --nhts-persons "%NHTS_PERSONS%" --nhts-trips "%NHTS_TRIPS%" --cbsa "%CBSA%" --output "%OUTPUT_DIR%" %LIMIT_ARG%
if errorlevel 1 exit /b 1

echo.
echo [4/4] Generating the weighted-NHTS validation figure...
%PYTHON% -c "from vaxim.deployment.visualizations import generate_nhts_mobility_validation; import sys; print(generate_nhts_mobility_validation(sys.argv[1], nhts_persons_csv=sys.argv[2], nhts_trips_csv=sys.argv[3], cbsa=sys.argv[4]))" "%OUTPUT_DIR%\weekly_trip_chains.csv" "%NHTS_PERSONS%" "%NHTS_TRIPS%" "%CBSA%"
if errorlevel 1 exit /b 1

echo.
echo Finished. The validation PNG is at:
echo %OUTPUT_DIR%\nhts_mobility_validation.png
