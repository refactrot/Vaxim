# Vaxim

`DatasetDownloader` fetches and caches the raw public inputs discussed for the
Vaxim population-generation pipeline. It uses only Python's standard library.

```python
from vaxim import DatasetDownloader

downloader = DatasetDownloader(
    data_dir="data",
    census_api_key="your-census-api-key",
)

# NPS, Virginia validation, ACS tables, HPS Week 41, and CDC county data.
files = downloader.download_all()

# Optional residential buildings for a later spatial-allocation stage.
osm_file = downloader.download_osm_residential_buildings(
    south=38.7,
    west=-77.3,
    north=39.0,
    east=-76.9,
    area_name="Fairfax",
)
```

Instead of passing the Census key directly, set the `CENSUS_API_KEY`
environment variable. Existing non-empty files are reused by default; pass
`overwrite=True` to refresh them.

To invoke every live source with the standard Virginia parameters, set
`CENSUS_API_KEY` and run `python -m tests.test_data_downloader`.

The downloaded files are raw source data. Demographic recoding, ACS category
aggregation, household construction, and allocation to buildings are separate
pipeline stages.
