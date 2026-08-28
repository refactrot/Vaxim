@echo off
setlocal
set "REQUEST_JSON=data\deployment\split_triangle\triangle_08\abm_uptake_request.json"
set "ROAD_EDGES_CSV=output\Hinds_County_MS_need_abm\need_webgl_edges.csv"
set "PYTHON=.venv\Scripts\python.exe"
%PYTHON% -m vaxim.abm.integrated_vaccination "%REQUEST_JSON%" --road-edges "%ROAD_EDGES_CSV%" --integrated-days 7 --integrated-agents 1000
if errorlevel 1 exit /b 1
for %%I in ("%REQUEST_JSON%") do set "OUTPUT_DIR=%%~dpIabm_uptake"
start "" "%OUTPUT_DIR%\vaccination_uptake_map.html"
start "" "%OUTPUT_DIR%\integrated_animation.html"
endlocal
