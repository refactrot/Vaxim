# Vaxim

`DatasetDownloader` fetches and caches the raw public inputs discussed for the
Vaxim population-generation pipeline. It uses only Python's standard library.

```python
from vaxim import DatasetDownloader

downloader = DatasetDownloader(
    data_dir="data",
    census_api_key="your-census-api-key",
)

# NPS, ACS controls and PUMS, CDC vaccination,
# LODES commuting flows, CCD schools, and OSM home/activity locations.
files = downloader.download_all(city="Fairfax", state="VA")

# OSM can also be downloaded independently.
osm_file = downloader.download_osm_residential_buildings(city="Fairfax", state="VA")
```

Instead of passing the Census key directly, set the `CENSUS_API_KEY`
environment variable. Existing non-empty files are reused by default; pass
`overwrite=True` to refresh them.

To invoke every live source for a city, set `CENSUS_API_KEY` and call
`download_all(city="Fairfax", state="VA")`.
The expanded download can be large. Disable individual sources with
`include_pums=False`, `include_lodes=False`, `include_schools=False`, or
`include_osm_activity=False`. LODES release years
lag other datasets, so the newest available state release is discovered unless
`lodes_year=...` is supplied explicitly.

The additional sources are also available independently:

```python
pums = downloader.download_acs_pums(state_fips="51", year=2021)
tracts = downloader.download_census_tract_geometries(
    city="Fairfax", state="VA", year=2021
)
lodes = downloader.download_lodes(state="VA")
schools = downloader.download_ccd_school_directory(state_fips="51", year=2021)
activities = downloader.download_osm_activity_locations(city="Fairfax", state="VA")
```

ACS PUMS supplies employment/school role and insurance variables. LODES
supplies block-level residence-to-workplace flows;
CCD supplies public-school IDs and locations; and OSM supplies candidate home,
school, and workplace features. Later pipeline stages synthesize the actual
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
`role`, `home_id`, `work_id`, `school_id`, and `health_insured`
from the extended public datasets downloaded by `DatasetDownloader`.
This implements the workflow in [Von Hoene et al. (2025)](https://doi.org/10.1371/journal.pcbi.1012439)
and its companion population-generation repository.

```python
from vaxim import SyntheticPopulationGenerator

generator = SyntheticPopulationGenerator(data_dir="data", seed=123)

# Generate exactly 10,000 adults over the census tracts intersecting Seattle's
# administrative boundary.
csv_path = generator.generate("Seattle", "WA", population=10_000)

# Omit population to query the 2021 ACS five-year adult city population.
csv_path = generator.generate("Seattle", "WA")
```

The same entry point is available from the command line; the third positional
argument is optional:

```console
python -m vaxim.preprocessing.population_generator Seattle WA 10000
python -m vaxim.preprocessing.population_generator Seattle WA
```

By default, the file is written to
`data/<city>_<state>_synthetic_population.csv`. The NPS donor survey contains
only respondents aged 18 and over, so both caller-supplied sizes and the
automatically queried ACS size are interpreted as adult populations. A smaller
requested population is allocated proportionally across census tracts that
intersect the city's administrative boundary, then fitted to tract-level sex,
race/ethnicity, age, education, and household-income marginals. Population
counts and ACS inputs use the generator's `year` (2021 by default). Cities that
cross county boundaries combine every tract with positive-area overlap; each
agent's `county` value is derived from that agent's home tract.

Extended attributes are generated as follows:

- `role` and the individual insurance propensity use weighted ACS PUMS person
  records. Roles are `worker`, `student`, `student_worker`, `unemployed`,
  `homemaker`, `retired`, or `not_in_labor_force`.
- `home_id` identifies an OSM residential building assigned within the agent's
  census tract. `home_latitude` and `home_longitude` contain that building's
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
- `school_id` is an enrollment-weighted `NCES-<ncessch>` ID for K-12 students
  or an `OSM-<type>-<id>` college/university activity ID for higher education.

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
its `CITY`, `STATE`, and `WEEK` constants before running it.
