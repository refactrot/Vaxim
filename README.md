# Vaxim

`DatasetDownloader` fetches and caches the raw public inputs discussed for the
Vaxim population-generation pipeline. It uses only Python's standard library.

```python
from vaxim import DatasetDownloader

downloader = DatasetDownloader(
    data_dir="data",
    census_api_key="your-census-api-key",
)

# NPS, ACS tables, HPS week 41, CDC county data, and OSM
# residential buildings inside Fairfax's OSM administrative boundary.
files = downloader.download_all(city="Fairfax", state="VA", hps_week_number=41)

# OSM can also be downloaded independently.
osm_file = downloader.download_osm_residential_buildings(city="Fairfax", state="VA")
```

Instead of passing the Census key directly, set the `CENSUS_API_KEY`
environment variable. Existing non-empty files are reused by default; pass
`overwrite=True` to refresh them.

To invoke every live source for a city, set `CENSUS_API_KEY` and call
`download_all(city="Fairfax", state="VA", hps_week_number=41)`.

You can choose any Household Pulse Survey CSV release from week 1 through week
42 with `hps_week_number=...`.

The downloaded files are raw source data. Demographic recoding, ACS category
aggregation, household construction, and allocation to buildings are separate
pipeline stages.

## Generate a synthetic population

`SyntheticPopulationGenerator` combines the downloaded NPS donor survey with
the four ACS tract tables using iterative proportional fitting (IPF), performs
truncate-replicate-sample (TRS) integerisation, and expands the result to one
CSV row per synthetic adult. The output includes the NPS health-behavior fields
alongside canonical demographic fields and census tract IDs.
This implements the workflow in [Von Hoene et al. (2025)](https://doi.org/10.1371/journal.pcbi.1012439)
and its companion population-generation repository.

```python
from vaxim import SyntheticPopulationGenerator

generator = SyntheticPopulationGenerator(data_dir="data", seed=123)

# Generate exactly 10,000 adults with the demographic and tract distribution
# of the county containing Seattle.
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
requested population is allocated proportionally across every census tract in
the city's county, then fitted to tract-level sex, race/ethnicity, age,
education, and household-income marginals. Population counts and ACS inputs use
the generator's `year` (2021 by default).
