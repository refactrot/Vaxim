# Population and mobility

## Public-data acquisition

`DatasetDownloader` downloads ACS, NPS, CDC, PUMS, LODES, Overture, OSM,
NHTS, and HRSA inputs. It uses `python-dotenv` for configuration and the
`overturemaps` command installed by the runtime requirements for housing exports.

Use `download_osm_parking_locations(county=..., state=...)` and
`download_osm_healthcare_locations(county=..., state=...)` for the current
placement inventories. Downloaded sites are candidate evidence, not venue
approvals or verified operating capacities. The retired campaign-inventory
API and its nonfunctional adapter have been removed.

To acquire population inputs from the command line:

```console
python -m vaxim.preprocessing.data_downloader --county "King County" --state WA
```

Add `--refresh` to replace the requested source files without deleting other
counties' cached inputs. Shared state/national source files may also be refreshed
when requested by that county workflow.

```python
from vaxim import DatasetDownloader

downloader = DatasetDownloader(
    data_dir="data",
    census_api_key="your-census-api-key",
)

# NPS, ACS controls and PUMS, CDC vaccination,
# LODES commuting flows and OSM home/activity locations.
files = downloader.download_all(county="Fairfax County", state="VA")

# OSM can also be downloaded independently.
osm_file = downloader.download_osm_residential_buildings(county="Fairfax County", state="VA")
```

Instead of passing the Census key directly, set the `CENSUS_API_KEY`
environment variable. Individual download methods generally reuse non-empty
cached files unless `overwrite=True` is supplied. `download_all()` follows
the same rule and preserves unrelated county files in `data/web`.

To invoke the population-generation sources for a county, set
`CENSUS_API_KEY` and call `download_all(county="Fairfax County", state="VA")`.
The expanded download can be large; disable individual sources with
`include_pums=False` or `include_lodes=False`. Activity POIs are intentionally
excluded by default; pass `include_osm_activity=True` only when needed, or let
the deployment optimizer download them while generating weekly mobility.
LODES release years
lag other datasets, so the newest available state release is discovered unless
`lodes_year=...` is supplied explicitly.

The additional sources are also available independently:

```python
pums = downloader.download_acs_pums(state_fips="51", year=2021)
tracts = downloader.download_census_tract_geometries(
    county="Fairfax County", state="VA", year=2021
)
lodes = downloader.download_lodes(state="VA")
activities = downloader.download_osm_activity_locations(county="Fairfax County", state="VA")
```

ACS PUMS supplies employment/school role and insurance variables. LODES
supplies block-level residence-to-workplace flows;
Overture supplies preferred housing locations, with OSM residential buildings
as fallback; OSM also supplies school and workplace features. Later pipeline
stages synthesize the actual
`home_id` and `work_id` values from these raw sources.

The downloaded files are raw source data. Demographic recoding, ACS category
aggregation, and allocation to residential buildings are separate pipeline
stages.

## Generate a synthetic population

`SyntheticPopulationGenerator` combines the downloaded NPS donor survey with
ACS tract tables using iterative proportional fitting (IPF), performs
truncate-replicate-sample (TRS) integerisation, and expands the result to one
CSV row per synthetic adult. The output includes the NPS health-behavior fields
alongside canonical demographic fields and census tract IDs. It then adds
`role`, `home_id`, `work_id`, and `health_insured`
from the extended public datasets downloaded by `DatasetDownloader`.
The fitting stages are implemented locally in
`vaxim/preprocessing/population_generator.py`; no sibling checkout is required.

```python
from vaxim import SyntheticPopulationGenerator

generator = SyntheticPopulationGenerator(data_dir="data", seed=123)

# Generate exactly 10,000 adults over the census tracts intersecting King County's
# administrative boundary.
csv_path = generator.generate("King County", "WA", population=10_000)

# Omit population to use the 2021 ACS five-year adult county total.
csv_path = generator.generate("King County", "WA")
```

The same entry point is available from the command line; the third positional
argument is optional:

```console
python -m vaxim.preprocessing.population_generator "King County" WA 10000
python -m vaxim.preprocessing.population_generator "King County" WA
```

By default, the file is written to
`data/<county>_<state>_synthetic_population.csv`. The NPS donor survey contains
only respondents aged 18 and over, so both caller-supplied sizes and the
automatically queried ACS size are interpreted as adult populations. A smaller
requested population is allocated proportionally across census tracts that
intersect the county's administrative boundary, then fitted to tract-level sex,
race/ethnicity, age, education, and household-income marginals. Population
counts and ACS inputs use the generator's `year` (2021 by default). Each run
uses the named county's tracts with positive-area overlap; every agent's
`county` value is the matched Census county name.

Extended attributes are generated as follows:

- `role` and the individual insurance propensity use weighted ACS PUMS person
  records. Roles are `worker`, `student`, `student_worker`, `unemployed`,
  `homemaker`, `retired`, or `not_in_labor_force`.
- `home_id` identifies a residential location assigned within the agent's
  census tract, using Overture housing where available and OSM buildings as fallback. `home_latitude` and `home_longitude` contain that building's
  centroid, and every repeated `home_id` has the same coordinates. When a tract
  has no mapped residential building, the nearest mapped residential building
  is used. These are synthetic assignments, not respondents' street addresses.
- `health_insured` preserves the PUMS individual propensity while matching the
  adult tract controls from ACS table B27001 at the requested population scale.
  The controlled total covers the complete city, including all intersecting
  county-equivalents.
- `vaccinated` uses each NPS response as an individual propensity while matching
  each intersecting county's CDC adult first-dose control exactly after
  rounding. Diagnostics record the selected CDC metric and date by county.
- `work_id` is a `LODES-<15-digit Census block>` activity ID sampled from the
  LODES origin-destination distribution conditional on the agent's home tract.
  Changed tract vintages are repaired with LODES block coordinates and Census
  tract polygons; missing flows then use the nearest represented tract before a
  same-county fallback. Multi-county cities retain separate flow distributions
  for every home county. `work_assignment_source` records which method was used.

## Render the population map

After generating a population with home coordinates, render every person into
a standalone, interactive WebGL HTML map:

```console
python -m vaxim.visualization.population_map \
  data/Seattle_WA_synthetic_population.csv \
  --output data/Seattle_WA_synthetic_population_map.html
```

The renderer packs the complete population into a compact binary vertex buffer
embedded in the HTML and draws it over interactive OpenStreetMap raster tiles.
It uses no external JavaScript libraries and supports pan, zoom, role colors,
point size, and opacity controls. Basemap tiles require an internet connection.
For a valid browser referrer and reliable tile loading, serve the output folder
locally rather than opening the HTML with a `file://` URL:

```console
python -m http.server 8000 --bind 127.0.0.1 --directory data
```

Then open `http://127.0.0.1:8000/Seattle_WA_synthetic_population_map.html`.
Only tiles visible in the current viewport are requested; the browser cache is
left enabled and OpenStreetMap attribution remains visible.

On Windows, [run_population_map.bat](../scripts/windows/run_population_map.bat)
downloads inputs, generates the population, and opens the resulting map. Pass
the county and state from the repository root.

```powershell
.\scripts\windows\run_population_map.bat "King County" WA
```

## Weekly NHTS donor-trip assignment

The optional mobility sidecar leaves the synthetic-population CSV unchanged.
It composes a week by sampling seven weighted 2017 NHTS donor *days* for each
agent (weekday donors Monday--Friday and weekend donors Saturday--Sunday),
matched to the agent's worker/student role. NHTS is a one-day diary survey, so
this preserves the observed daily chain distribution but is not a measured
seven-day panel for the same person.

Homes are the existing synthetic home coordinates. Work and school are fixed,
real OSM anchors selected once using a gravity choice from home. Other stops
are real OSM POIs selected from the current stop using distance and OSM
capacity/building-level attraction weights. The output records the exact agent,
time, donor diary, and OSM location for every trip; it has no calibration loop.

Download or refresh OSM activity data so restaurants, recreation, errands,
schools, and workplaces are included; `--refresh` avoids reusing an older
cached OSM response.

The downloader can acquire the mobility inputs together using county and state
parameters. NHTS is published nationally, so it downloads the official 2017
archive once and stores the person/trip tables under the requested county/state
mobility cache; use the relevant CBSA in the assignment command.

```python
mobility = DatasetDownloader("data").download_weekly_mobility_inputs(
    county="Cook County", state="IL"
)
```

```console
python -m vaxim.mobility.poi_catalog \
  data/web/osm/chicago_IL_activity_locations.osm.json \
  --output data/mobility/chicago_pois.csv

python -m vaxim.mobility.weekly_trip_assignment \
  data/chicago_il_synthetic_population.csv \
  data/mobility/chicago_pois.csv \
  --nhts-persons C:/path/to/perpub.csv \
  --nhts-trips C:/path/to/trippub.csv \
  --cbsa 16980 \
  --output data/mobility/chicago_week \
  --population-limit 500
```

The CLI writes `weekly_trip_legs.csv`, `weekly_visits.csv`, `weekly_trip_chains.csv`, and
`weekly_anchor_assignments.csv`. For a full population, omit
`--population-limit`; expect large output files because it writes every
person-day and individual trip explicitly.

## Need-based ABM

`vaxim.abm` is an independent, non-generative alternative to the weekly NHTS
diary sidecar. It rebuilds each simulated day from fixed home/work/school
anchors and accumulating restaurant, recreation, and errand needs, then
replays the trips through a co-location disease model. It does not replace the
weekly mobility pipeline or the deployment workflow's simulator.

Use a Vaxim synthetic-population CSV and the real-OSM POI catalog created by
the mobility downloader. Homes come from the population coordinates; worker
and student anchors are assigned once from nearby workplace and school POIs.
The catalog must contain restaurants, recreation, and errands; workplace and
school categories are optional for populations without those roles.

```console
python -m vaxim.abm.runner data/chicago_il_synthetic_population.csv data/web/mobility/Cook_County_IL_pois.csv --output output/chicago_need_abm --days 30
```

Copy and edit [need_mobility.yaml](../vaxim/abm/config/need_mobility.yaml) for
scenario constants, then pass it with `--config`. The runner writes
`need_trip_legs.csv`, `need_trip_chains.csv` (one row per agent-day, including
stay-home days), `need_agent_ticks.csv` (a representative 1,000-agent fixed-tick
disease/location trace by default), and `need_seird_counts.csv` (full-population
SEIRD counts at every tick). Set `--trace-agent-count 0` only when a complete
per-agent trace is genuinely needed. `vaxim.abm.decision_maker` also exposes `shelter_in_place(agent)` and
`vaccinate(agent)` placeholders, each returning `0.5`; v1 intentionally does
not invoke them so they do not alter the calibrated mobility behavior.

Each normal run resolves the population's county to an NHTS CBSA, then loads a
Vaxim-owned calibration cached at
`output/calibration/nhts_2017_cbsa_<code>_need_scheduler.json`. The first run
for a CBSA fits it from 100 agents over seven days; later runs reuse that profile
without the calibration delay. When the public-use release has no eligible
records for a resolved CBSA, Vaxim uses NHTS's national `XXXXX` fallback and
records that decision in the cache report. Refresh a CBSA's fit explicitly with
`--refresh-nhts-calibration`, or bypass the cache with
`--skip-nhts-calibration`.

To run a calibration directly after downloading the national NHTS tables:

```console
python -m vaxim.abm.calibrate_nhts_2017 data/Hinds_County_MS_synthetic_population.csv data/deployment/split_triangle/triangle_08/abm_uptake/derived_mobility_pois.csv
```

The calibration records every grid trial and fits activity shares,
origin-destination flows, trip counts, and complete daily chains.

The default profile now uses 60-minute ticks for practical county-scale runs.
Its infection and reinfection probabilities compound the former 5-minute
values over an hour, while it uses one bounded contact batch per hour. This is
a performance-oriented approximation:
arrivals and disease transitions are visible hourly, so validate outcomes
against the original 5-minute profile before using it for calibration.

Generate the road-routed interactive WebGL viewer after a simulation by passing
the tick trace and Vaxim's directed OSM road-edge CSV. It animates agents along
shortest road paths, supports selecting/following an agent, and includes a
click-scrubbable SEIRD chart. Keep the generated HTML and JSON together and
serve their directory over HTTP. MapLibre and deck.gl assets are bundled
locally and copied beside the viewer; basemap tiles still require internet access.

```console
python -m vaxim.abm.visualization output/chicago_need_abm/need_agent_ticks.csv data/web/osm/Cook_County_IL_road_edges.csv --population data/chicago_il_synthetic_population.csv --output output/chicago_need_abm/need_webgl.html
python -m http.server --directory output/chicago_need_abm
```

The viewer defaults to a 1,000-agent display sample. With `--population`, it
uses deterministic stratified sampling across tract, age group, sex, and
race/ethnicity; pass `--seed` to reproduce or vary that display sample.

On Windows, [run_need_based_abm.bat](../scripts/windows/run_need_based_abm.bat) runs the ABM and
viewer using explicit input paths:

```console
.\scripts\windows\run_need_based_abm.bat POPULATION_CSV POI_CSV ROAD_EDGES_CSV OUTPUT_DIR [DAYS] [CONFIG_YAML] [POPULATION_LIMIT]
```

Inputs must already exist; the defaults are seven days and a 1,000-agent trace.

For the mixed uptake experiment, [run_integrated_vaccination_abm.bat](../scripts/windows/run_integrated_vaccination_abm.bat)
runs nine full-population uptake-only seeds plus one 1,000-agent, seven-day
vaccination-and-SEIRD animation seed:

```console
.\scripts\windows\run_integrated_vaccination_abm.bat REQUEST_JSON ROAD_EDGES_CSV [DAYS] [DISPLAY_AGENTS]
```

Serve the reported output directory over HTTP to open the generated viewers.
