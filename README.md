# Vaxim

`DatasetDownloader` fetches and caches the raw public inputs discussed for the
Vaxim population-generation pipeline. It uses only Python's standard library.

```python
from vaxim import DatasetDownloader

downloader = DatasetDownloader(
    data_dir="data",
    census_api_key="your-census-api-key",
)

# NPS/HPS, ACS controls and PUMS, CDC vaccination and PLACES,
# LODES commuting flows, CCD schools, and OSM home/activity locations.
files = downloader.download_all(city="Fairfax", state="VA", hps_week_number=41)

# OSM can also be downloaded independently.
osm_file = downloader.download_osm_residential_buildings(city="Fairfax", state="VA")
```

Instead of passing the Census key directly, set the `CENSUS_API_KEY`
environment variable. Existing non-empty files are reused by default; pass
`overwrite=True` to refresh them.

To invoke every live source for a city, set `CENSUS_API_KEY` and call
`download_all(city="Fairfax", state="VA", hps_week_number=41)`.
The expanded download can be large. Disable individual sources with
`include_pums=False`, `include_lodes=False`, `include_schools=False`,
`include_places=False`, or `include_osm_activity=False`. LODES release years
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
places = downloader.download_cdc_places_tracts(state="VA", release=2025)
activities = downloader.download_osm_activity_locations(city="Fairfax", state="VA")
```

ACS PUMS supplies household grouping, employment/school role, commuting, and
insurance variables. LODES supplies block-level residence-to-workplace flows;
CCD supplies public-school IDs and locations; CDC PLACES supplies tract-level
depression and lack-of-insurance estimates; and OSM supplies candidate home,
school, and workplace features. Later pipeline stages synthesize the actual
`home_id` and `work_id` values from these raw sources.

You can choose any Household Pulse Survey CSV release from week 1 through week
42 with `hps_week_number=...`.

The downloaded files are raw source data. Demographic recoding, ACS category
aggregation, household construction, and allocation to buildings are separate
pipeline stages.

## Generate a synthetic population

`SyntheticPopulationGenerator` combines the downloaded NPS donor survey with
ACS tract tables using iterative proportional fitting (IPF), performs
truncate-replicate-sample (TRS) integerisation, and expands the result to one
CSV row per synthetic adult. The output includes the NPS health-behavior fields
alongside canonical demographic fields and census tract IDs. It then adds
`role`, `home_id`, `work_id`, `school_id`, `depression`, and `health_insured`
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
counts and ACS inputs use the generator's `year` (2021 by default).

Extended attributes are generated as follows:

- `role` and the individual insurance propensity use weighted ACS PUMS person
  records. Roles are `worker`, `student`, `student_worker`, `unemployed`,
  `homemaker`, `retired`, or `not_in_labor_force`.
- `home_id` groups adults into income-consistent synthetic households using the
  joint PUMS distribution of adult household size and household income. It is a
  synthetic identifier, not a street address. PUMS inputs must include `HINCP`.
- `health_insured` preserves the PUMS individual propensity while matching the
  adult tract controls from ACS table B27001 at the requested population scale.
- `depression` is assigned from CDC PLACES tract crude prevalence, with
  controlled county-wide rounding for small requested populations.
- `vaccinated` uses each NPS response as an individual propensity while matching
  the CDC county adult first-dose control exactly after rounding. Diagnostics
  record the selected CDC metric and date.
- `work_id` is a `LODES-<15-digit Census block>` activity ID sampled from the
  LODES origin-destination distribution conditional on the agent's home tract.
  Changed tract vintages are repaired with LODES block coordinates and Census
  tract polygons; missing flows then use the nearest represented tract before a
  county fallback. `work_assignment_source` records which method was used.
- `school_id` is an enrollment-weighted `NCES-<ncessch>` ID for K-12 students
  or an `OSM-<type>-<id>` college/university activity ID for higher education.
