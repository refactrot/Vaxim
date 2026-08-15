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
