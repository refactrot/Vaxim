@echo off
setlocal EnableExtensions
cd /d "%~dp0..\.." || exit /b 1

REM Usage: run_split_fleet_optimizer.bat "County Name" ST K_MIN K_MAX [MUA_FRACTION] [MIN_VAN_SEPARATION_KM]
if "%~4"=="" goto :usage
set "COUNTY=%~1"
set "STATE=%~2"
set "K_MIN=%~3"
set "K_MAX=%~4"
set "MUA_FRACTION=%~5"
if "%MUA_FRACTION%"=="" set "MUA_FRACTION=0.33"
set "MIN_VAN_SEPARATION_KM=%~6"
if "%MIN_VAN_SEPARATION_KM%"=="" set "MIN_VAN_SEPARATION_KM=0"
set "PYTHON=.venv\Scripts\python.exe"
set "COUNTY_KEY=%COUNTY: =_%"
set "WEEK_OUTPUT=output\%COUNTY_KEY%_%STATE%_week"

if not exist "%PYTHON%" (
  echo Python environment not found: "%PYTHON%"
  exit /b 1
)
"%PYTHON%" -m vaxim.deployment.dual_optimizer --county "%COUNTY%" --state "%STATE%" --trip-legs "%WEEK_OUTPUT%\weekly_trip_legs.csv" --pois "data\web\mobility\%COUNTY_KEY%_%STATE%_pois.csv" --population "data\%COUNTY_KEY%_%STATE%_synthetic_population.csv" --output-dir "%WEEK_OUTPUT%\split_fleet" --k-min %K_MIN% --k-max %K_MAX% --mua-van-fraction %MUA_FRACTION% --min-van-separation-km %MIN_VAN_SEPARATION_KM% --time-limit-seconds 30
exit /b %errorlevel%

:usage
echo Usage: %~nx0 "County Name" ST K_MIN K_MAX [MUA_FRACTION] [MIN_VAN_SEPARATION_KM]
echo Example: %~nx0 "Hinds County" MS 2 6 0.33 5
exit /b 2
