@echo off
setlocal
cd /d "%~dp0"
if "%~2"=="" goto :usage

rem ---- Edit these constants --------------------------------------------------
set "COUNTY=%~1"
set "STATE=%~2"
set "DISEASE=%~3"

rem ---- Optional launcher settings -------------------------------------------
set "PYTHON=.venv\Scripts\python.exe"
set "PORT=8000"
set "COUNTY_FILE=%COUNTY: =_%"
set "POPULATION_CSV=data\%COUNTY_FILE%_%STATE%_synthetic_population.csv"
set "MAP_HTML=data\%COUNTY_FILE%_%STATE%_synthetic_population_map.html"

if not exist "%PYTHON%" (
    echo Python environment not found: %PYTHON%
    exit /b 1
)

echo.
echo [1/4] Downloading data for %COUNTY%, %STATE%...
"%PYTHON%" -m vaxim.preprocessing.data_downloader --county "%COUNTY%" --state "%STATE%"
if errorlevel 1 goto :error

echo.
echo [2/4] Generating the synthetic population...
"%PYTHON%" -m vaxim.preprocessing.population_generator "%COUNTY%" "%STATE%" --output "%POPULATION_CSV%"
if errorlevel 1 goto :error

echo.
echo [3/4] Rendering the WebGL population map...
"%PYTHON%" -m vaxim.visualization.population_map "%POPULATION_CSV%" --output "%MAP_HTML%"
if errorlevel 1 goto :error

echo.
echo [4/4] Starting the map server on http://localhost:%PORT%/ ...
start "Vaxim map server" /D "%CD%" "%PYTHON%" -m http.server %PORT% --directory data
timeout /t 2 /nobreak >nul
start "" "http://localhost:%PORT%/%COUNTY_FILE%_%STATE%_synthetic_population_map.html"
echo Map opened. Leave the Vaxim map server window running while using it.
exit /b 0

:error
echo.
echo Pipeline stopped because a step failed.
exit /b 1

:usage
echo Usage: %~nx0 "County Name" ST
exit /b 2
