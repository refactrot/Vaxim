# Vaxim

Vaxim builds synthetic adult populations, assigns mobility, places mobile
vaccination sites, schedules vans, and simulates uptake. Results describe
planning scenarios under explicit assumptions, not operational forecasts.

## Repository layout

| Path | Purpose |
| --- | --- |
| `vaxim/preprocessing/` | Public-data acquisition and synthetic populations |
| `vaxim/mobility/` | NHTS diary assignment, POI catalogs, and validation |
| `vaxim/deployment/` | Scenario state, agents, jobs, placement, and browser UI |
| `vaxim/routing.py`, `vaxim/routing_cli.py` | Van scheduling and routing CLI |
| `vaxim/abm/` | Need-based mobility, uptake, calibration, and animation |
| `vaxim/abm/_vendor/` | Required bundled renderer and browser assets |
| `vaxim/visualization/` | Population and uptake-validation maps |
| `evaluation/` | Research and evaluation notebooks |
| `training/` | Synthetic uptake-proxy training |
| `tests/` | Offline automated regression tests |
| `scripts/` | Manual provider smoke check and environment snapshot utility |
| `data/`, `output/`, `.vaxim/` | Ignored downloads, generated outputs, and saved scenarios |

See [repository review](docs/repository-review.md) for the completed cleanup and verification results.

## Unified map and chat interface

Vaxim's local browser interface keeps the generated maps and the master-agent
conversation in one workspace. It includes the road-path builder, WebGL
renderer, and pinned browser assets needed for ABM animations; no separate
ASSIP-26 checkout is required.

### Fresh laptop setup

Install 64-bit Python 3.12 and Git, clone this repository, and run the commands
for your operating system from the repository root.

Windows:

```console
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
copy .env.example .env
.venv\Scripts\python.exe run_vaxim_ui.py
```

macOS or Linux:

```console
python3.12 -m venv .venv
.venv/bin/python -m pip install -e .
cp .env.example .env
.venv/bin/python run_vaxim_ui.py
```

The remaining `python` examples assume this environment is activated (or that
you substitute its Python executable). Multiline examples using `\` are POSIX
shell syntax; on Windows, run them as a single line.

Before launching, replace the placeholder values in `.env`. `GROQ_API_KEY` is
the normal chat-model key. `GEMINI_API_KEY` is the second chat fallback and powers
opt-in grounded outbreak research. Set `OPENAI_API_KEY` to enable the optional
third chat fallback, which uses `gpt-5-nano` unless `OPENAI_MODEL` overrides it.
A `CENSUS_API_KEY` is required to download
and generate fresh county populations. The WHO ICD credentials are required
only for live ICD-11 disease validation. Tavily, Brave, and Serper keys are
optional search alternatives; when none is configured, Vaxim uses the `ddgs`
package installed by `requirements.txt`.

The repository plus the completed `.env` file are the only local project files
needed. Internet access is still required for model calls, public-data
downloads, OpenStreetMap tiles, and other live services. Generated data,
scenario state, and outputs are created locally as Vaxim runs.

The launcher binds only to `127.0.0.1:8765` and opens the default browser. The
right-hand chat accepts the same natural-language requests and slash commands
as the master terminal. It is collapsed on launch; generated Population,
Candidates, Routes, Animation, Uptake, and integrated ABM views appear in the
main workspace as they become available.

Browser messages, concise process summaries, and visualization availability
are saved with the active scenario under `.vaxim/scenarios`. Refreshing or
restarting restores the most recently active scenario. This is a local tool:
it has no hosted deployment, user accounts, or network authentication, so do
not expose its port beyond the local machine.

### Fast live demonstrations

Set `VAXIM_DEMO_CACHE=1` in `.env` before launching Vaxim to reuse complete,
same-geography population, plan-triangle, route, uptake, and paired infection
comparison artifacts from prior saved
scenarios. Reused outputs are explicitly identified as cached in the chat and
retain their original files; Vaxim does not present them as newly calculated.
Set it back to `0` (or remove it) to run every stage fresh.

Simulation reuse checks the population, behavior model, POIs, selected sites,
route schedule, daily capacities, duration, seeds, and simulator/configuration
versions. Missing or incompatible outputs run normally and become reusable
after they complete. Chat responses are generated live and are never cached.
Cached routes retain their original dates and any partial-routing status.
Reusable artifact metadata is retained separately from saved chats, so deleting
a chat does not discard matching cached results. This metadata excludes chat
history and AI replies.
In demo mode AI calls have a 24-second budget, short provider timeouts, and
bounded handling of token-quota resets; unavailable AI services still report
an unavailable response instead of claiming that work completed.

To index compatible legacy Riverside city outputs and verify the six-prompt
demonstration with real AI calls, run:

```console
python -m scripts.benchmark_riverside_demo --prepare --require-cached
```

The report is saved to `output/riverside_demo_benchmark.json` and fails if
the full sequence takes 300 seconds or more, starts a compute job, lacks the
requested outputs, or cannot obtain live AI responses. If required outputs
do not exist yet, omit `--require-cached` for a preparation run (which can
take longer), then repeat the timed cached check. The local `.env` must
contain `VAXIM_DEMO_CACHE=1` when launching the browser UI as well.
The default geography reply in this benchmark is the exact short answer `city`;
the check requires a live AI interpretation of that reply. Pending geography
answers use an explicit model schema rather than literal-answer matching. Use
`python -m scripts.evaluate_geography_clarification` to test repeated short
answers, paraphrases, negation and an unresolved question against the live model.

Population map reuse caches the population CSV and packed coordinates, agent
IDs and attributes under `data/.map_data`; it renders fresh HTML from the
current design instead of reusing saved map HTML. Missing map HTML never
invalidates a usable population dataset. The default street background loads
only visible tiles, and the viewer also offers terrain and local-street
backgrounds. Failed online tile requests fall back to local OSM roads without
displaying server-error images. Set `VAXIM_MAP_TILE_URL` to an empty value for
local-only population maps.

The candidate, route and uptake maps also embed these streets, so their
backgrounds do not depend on external raster-tile access. To repair older saved
maps without recomputing their results, run `python -m scripts.repair_map_basemaps`.

## Master-agent terminal

`vaxim.deployment` provides a user-directed, checkpointed terminal. The
**master agent** is the only user-facing agent: it dispatches the internal
research, data, optimization, routing, ABM, and results specialists needed to
answer the current user message. Specialists share one saved scenario and
artifact graph, but they never select a candidate, change a trade-off priority,
start unrelated work, or ask the user for preferences.

Run it with `python run_deployment.py` or:

```console
python -m vaxim.deployment.terminal
```

Start a scenario, ask the master for work, inspect candidates, and make the
placement decision explicitly:

```console
vaxim> /new city="Hinds County" state=MS outbreak=measles
vaxim> /triangle triangle-request.json
vaxim> /jobs
vaxim> /show candidates
vaxim> /select triangle_05
vaxim> /route route-request.json
vaxim> /train-behavior behavior-request.json
vaxim> /simulate-uptake uptake-request.json
vaxim> Which selected sites have the highest simulated uptake under the current capacities?
```

Natural-language messages are dispatched once by the user-facing master to
permission-scoped intake/validation, research, data, optimization, routing,
ABM, or results/context specialists. The specialists use one scenario-aware
tool registry, so natural-language requests and slash commands share the same
prerequisite, authorization, active-job, candidate-selection, and persistence
rules. Long-running actions are always explicit managed jobs. Supply their typed JSON request file with
`/population`, `/mobility`, `/triangle`, `/route`, `/train-behavior`, or
`/simulate-uptake`, then inspect the job using `/jobs` or `/job <id>`. Scenario JSON and compact artifact
metadata are saved in `.vaxim/scenarios/`; raw populations, maps, and other
large outputs remain file artifacts and are not put in LLM prompts.

For example, `triangle-request.json` provides the county/state, synthetic
population, weekly trip-leg and POI CSV paths, output directory, and `k_min` /
`k_max`. The route and uptake request files must name explicit capacities; Vaxim
does not invent depot capacity or schedule availability.

The behavior trainer uses the synthetic population's `vaccinated` field as a
baseline propensity label. Because that field has no vaccination date or
provider/site outcome, uptake and depot/van-choice results are always labeled
**synthetic behavioral scenarios**, not observed behavioral forecasts.

### Bayesian uptake-proxy training

When observed vaccination data are unavailable, train the Bayesian synthetic
uptake proxy from the population's `vaccinated` field. It saves the model,
training report, and a provenance manifest under `training/artifacts` by
default:

```console
.venv\Scripts\python.exe training\train_vaccination_proxy.py --population data\Hinds_County_MS_synthetic_population.csv --output-dir training\artifacts\hinds_county_ms
```

Use the saved model only for synthetic site-capacity and access scenarios; it
is not observed uptake or a real-world forecast.

The terminal's placement tools operate on auditable inputs and never silently
choose a hospital, open a facility, or select a trade-off profile. `MasterAgent`,
`MasterTerminal`, `Scenario`, `ScenarioStore`, `MasterOperations`, and the typed
operation request models are the supported deployment API. Historical
`.vaxim/runs` records from the retired tool-calling workflow are intentionally
not migrated or resumed.

## Operational vehicle routing

`vaxim.routing` turns operator-approved stops into a dated van schedule. It is
separate from the county-scale placement optimizer: every supplied stop is
scheduled once in the requested horizon, or is returned with an explicit reason
when it cannot fit. Vans return to a provided depot to reload between trips.

```python
from vaxim.routing import Depot, RoutingOptions, VaccinationStop, plan_routes

plan = plan_routes(
    "2026-09-01", 14, 3,
    [Depot("hospital-a", 47.61, -122.34)],
    [VaccinationStop("library", 47.60, -122.31, doses_required=75, service_minutes=120)],
    RoutingOptions(van_dose_capacity=100, daily_route_minutes=480),
    travel_minutes={"hospital-a|library": 12, "library|hospital-a": 12},
)
```

Use directed ``"from|to"`` (or ``(from, to)``) minute entries for road-routing
data. Missing entries fall back to a clearly labelled Haversine/speed estimate.
The OR-Tools result is a fast best-feasible schedule, not a proof of global
optimality.

To obtain an auditable local road graph, use
`DatasetDownloader("data").download_osm_road_edges(county="King County", state="WA")`.
It caches directed OSM `highway` edges for the county's Nominatim bounding box;
these edge geometries still need a road-router or speed model to become a
travel-time matrix.

For a graph path between two ``(latitude, longitude)`` points, call
`shortest_path(edges_csv, start_latlon, end_latlon)` from `vaxim.routing`.
It snaps both coordinates to the nearest graph nodes and returns the ordered
directed OSM node IDs using A* with `length_meters` as cost.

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
python -m http.server 8000 --directory data
```

Then open `http://localhost:8000/Seattle_WA_synthetic_population_map.html`.
Only tiles visible in the current viewport are requested; the browser cache is
left enabled and OpenStreetMap attribution remains visible.

On Windows, [run_population_map.bat](run_population_map.bat) runs the complete
download, generation, rendering, serving, and browser-opening workflow. Edit
its county, state, and optional disease arguments before running it, for
example: `run_population_map.bat "King County" WA measles`.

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

Copy and edit [need_mobility.yaml](vaxim/abm/config/need_mobility.yaml) for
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

On Windows, [run_need_based_abm.bat](run_need_based_abm.bat) runs the ABM and
viewer using explicit input paths:

```console
run_need_based_abm.bat POPULATION_CSV POI_CSV ROAD_EDGES_CSV OUTPUT_DIR [DAYS] [CONFIG_YAML] [POPULATION_LIMIT]
```

Inputs must already exist; the defaults are seven days and a 1,000-agent trace.

For the mixed uptake experiment, [run_integrated_vaccination_abm.bat](run_integrated_vaccination_abm.bat)
runs nine full-population uptake-only seeds plus one 1,000-agent, seven-day
vaccination-and-SEIRD animation seed:

```console
run_integrated_vaccination_abm.bat REQUEST_JSON ROAD_EDGES_CSV [DAYS] [DISPLAY_AGENTS]
```

Serve the reported output directory over HTTP to open the generated viewers.

## Mobile vaccination-van placement

`vaxim.deployment.optimizer` implements a ClientCover radius-search model
for a completed weekly mobility run. An agent is covered if any activity POI
they visit is within the selected geodesic radius of an existing healthcare
location or a selected non-garage parking location. Healthcare locations are
fixed coverage and do not consume the mobile-van budget.

The solver uses exact OR-Tools set cover at each candidate radius and binary
searches the sorted unique activity-to-facility distances for every requested
budget. It defaults to full coverage; `--coverage-target 0.95` allows five
percent of clients to remain uncovered. The frontier CSV has one row per van,
with rows for each budget joined by `solution_id`.

### Fixed ε-constraint triangle frontier

`--epsilon-triangle-frontier` returns ten fixed coverage / MUA-P desert /
resource policy profiles. Desert clients are people whose synthetic home lies
in an HRSA MUA/P polygon; their coverage is still measured at routine activity
POIs. Each profile sets explicit minimum overall coverage, minimum MUA/P
coverage, and a fleet cap, then finds the smallest feasible common radius.
Resources mean fewer vans. The output preserves infeasible profiles and marks
duplicate site plans rather than silently replacing them.

For operationally simpler plans, `run_epsilon_triangle_frontier.bat` uses the
same ten triangle points as a **split fleet**: coverage/desert weights allocate
routine versus MUA-reserved vans, while the resource weight reduces total fleet
size. This avoids requiring one set of vans to meet both coverage objectives.

```console
python -m vaxim.deployment.optimizer \
  --epsilon-triangle-frontier --county "King County" --state WA \
  --trip-legs output/King_County_WA_week/weekly_trip_legs.csv \
  --pois data/web/mobility/King_County_WA_pois.csv \
  --population data/King_County_WA_synthetic_population.csv \
  --output output/King_County_WA_week/epsilon_triangle.csv \
  --k-min 1 --k-max 6 \
  --coverage-min 0.70 --coverage-max 0.95 \
  --desert-coverage-min 0.50 --desert-coverage-max 0.95
```

For large counties, the optimizer automatically applies greedy activity-location
clustering only when the estimated activity-to-facility pair count exceeds
10 million. The default clustering radius is 250 m; adjust it with
`--max-distance-pairs` and `--cluster-radius-km` when needed.
Use `--disable-clustering` to preserve original activity locations while
letting the spatial index handle large inputs; the full pipeline uses this
mode by default.

Passing `--sensitivity-analysis` to the optimizer CLI additionally writes sensitivity frontiers for 100% routine-path
coverage and for the configured coverage target without fixed healthcare
coverage. `coverage_concentration.csv` reports, for each solution, how many
serviced activity POIs greedily account for 95% of physically covered clients.
The full pipeline does not enable sensitivity analysis by default. It sets a
30-second CP-SAT limit for each radius test (not for the entire workflow); a
`FEASIBLE` status is a valid solution that was not proven minimum within that
limit, while `OPTIMAL` is proven minimum.

```console
python -m vaxim.deployment.optimizer \
  --county "King County" --state WA \
  --trip-legs output/King_County_WA_week/weekly_trip_legs.csv \
  --pois data/web/mobility/King_County_WA_pois.csv \
  --output output/King_County_WA_week/mobile_van_pareto_frontier.csv \
  --k-min 1 --k-max 10 --coverage-target 1.0
```

Generate an interactive map for any one-based frontier CSV row; it resolves
the row's full `solution_id`, so every van in that solution is shown alongside
all existing healthcare locations.

```python
from vaxim.deployment.visualizations import generate_optimizer_map

generate_optimizer_map(
    "output/King_County_WA_week/mobile_van_pareto_frontier.csv",
    "data/web/osm/King_County_WA_healthcare_locations.csv",
    row_number=1,
)
```

For a fresh county, [run_full_mobile_van_pipeline.bat](run_full_mobile_van_pipeline.bat)
runs the complete population, weekly mobility, validation, facility-download,
optimizer, and map workflow. Provide the county and state; optional arguments
set the inclusive van-budget range and coverage target:

```console
run_full_mobile_van_pipeline.bat "Catron County" NM 1 6 0.95
```

Its final step writes `mobile_van_pareto_frontier.png` and one interactive
HTML map for each distinct optimizer solution in the frontier CSV.

For a bounded pilot in a large county, pass a sixth population-size argument:

```console
run_full_mobile_van_pipeline.bat "Cook County" IL 1 6 0.95 10000
```

## Tests and evaluation notebooks

Install the additional development dependencies into the same environment:

```console
python -m pip install -r requirements-dev.txt
python -m pip check
python -m pytest
```

Open the notebooks in `evaluation/` with a notebook-capable editor and select
this environment's Python kernel. Read each notebook's configuration before
running: county data and saved artifacts are generated locally, and some
notebooks call live data/model providers. The notebooks are not offline tests.

The test suite uses temporary fixtures and requires no live provider calls.
The manual Groq check is `python scripts/groq_smoke.py`; it requires a configured
API key and makes a real model request.

## Installation and reproducibility

`pyproject.toml` supports editable installs and wheels on Python 3.12. Installing
the package also provides `vaxim-ui`, `vaxim-terminal`, `vaxim-download`, and
`vaxim-population` commands. UI images, ABM configuration, and the bundled
renderer assets are included in the wheel. Relative data/output paths are
resolved from your working directory.

`requirements.txt` contains runtime version ranges. The development extra
(`requirements-dev.txt`) installs tests and a notebook kernel.
[requirements-lock-windows-py312.txt](requirements-lock-windows-py312.txt) records
the tested Windows/Python 3.12 dependency versions, including transitive,
development, and build dependencies. It is a platform-specific version snapshot,
not a cross-platform or hash-verified lockfile. For that environment:

```console
python -m pip install -r requirements-lock-windows-py312.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest
```

After an intentional dependency update, regenerate the snapshot using:

```console
python scripts/snapshot_requirements.py --output requirements-lock-windows-py312.txt
```

Retain inputs, seeds, configuration, and outputs alongside the environment
snapshot for research reproducibility. New training artifacts stay local under
`training/artifacts/`; they are no longer tracked in Git.

The routing launcher requires an explicit campaign date:

```console
run_vaccination_scheduler.bat "County Name" ST SITE_PLAN_K VAN_COUNT START_DATE [HORIZON_DAYS] [VAN_CAPACITY] [SERVICE_MINUTES]
```

See [architecture](docs/architecture.md) for module ownership and supported
compatibility imports.

## Conversational planning and infection comparisons

The web planner uses the configured AI provider to distinguish questions from
requests to do work, interpret follow-up choices, and explain completed results.
A conversational turn does not create a failed workflow. Planning requests can
prepare available data immediately, pause for missing placement choices, and
resume routing and simulation after the user selects a candidate and fleet.
Geography changes invalidate dependent outputs, including their visible maps.
Provider failures are reported explicitly; they do not silently trigger a
keyword-based substitute workflow.

After routing a selected plan, ask about infection with and without that plan.
The comparison runs the real SEIRD engine over the same representative sample
of up to 1,000 people, the campaign duration, and five paired random seeds.
The no-plan arm retains existing vaccination status and removes the additional
campaign. The plan arm follows the route's scheduled daily doses, scaled to the
sample fraction with cumulative rounding. Reports include
final S/E/I/R/D counts, incident infection events, peak infectious counts and
infectious person-days, along with means, sample standard deviations and paired
differences. Explicit restart requests create a fresh experiment directory.
Each experiment saves input hashes, sampled IDs, seeds, resolved configuration,
replicate results, aggregate counts and an HTML comparison. These are synthetic
sample outcomes under the configured disease assumptions, not calibrated
population forecasts; vaccination protection is immediate in this model.

Run the offline conversation and experiment contracts with:

```console
python -m pytest tests/test_conversation_workflow.py tests/test_infection_comparison.py tests/test_autonomous_supervisor.py
```

For a separate live-provider intent check (requires configured credentials):

```console
python -m scripts.evaluate_conversation --live --delay 10 --output output/conversation_eval.json
```

The live report records provider calls and counts provider failures or offline
fallbacks as failures. It checks interpretation; browser execution is a separate
end-to-end check.
