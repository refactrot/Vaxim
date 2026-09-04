"""Bulk acquisition must never discard another county's cached artifacts."""
from pathlib import Path
from unittest.mock import Mock

import pytest

from vaxim.preprocessing.data_downloader import DatasetDownloader


@pytest.mark.parametrize("overwrite", [False, True])
def test_bulk_download_preserves_other_counties_and_forwards_refresh(tmp_path, monkeypatch, overwrite):
    downloader = DatasetDownloader(tmp_path, census_api_key="test")
    other = tmp_path / "web" / "osm" / "Other_County_WA_boundary.json"
    other.parent.mkdir(parents=True)
    other.write_text("other county", encoding="utf-8")
    calls = []
    for name in ["download_census_tract_geometries", "download_nps_survey",
                 "download_acs_tract_groups", "download_cdc_county_vaccination",
                 "download_osm_residential_buildings", "download_acs_pums",
                 "download_lodes", "download_osm_activity_locations",
                 "_download_housing_locations_with_fallback"]:
        mock = Mock(return_value=tmp_path / "requested-input")
        monkeypatch.setattr(downloader, name, mock)
        calls.append(mock)
    monkeypatch.setattr(downloader, "_county_fips_from_acs", lambda **kwargs: "033")
    downloader.download_all(county="King County", state="WA", overwrite=overwrite, include_osm_activity=True)
    assert other.read_text(encoding="utf-8") == "other county"
    assert all(call.call_count == 1 and call.call_args.kwargs["overwrite"] is overwrite for call in calls)
