"""Download the raw public datasets used by Vaxim population generation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
import csv
import argparse
import zipfile
from datetime import date as calendar_date
from pathlib import Path
from typing import Any, BinaryIO, Callable, Iterable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from dotenv import load_dotenv
from vaxim.progress import report_progress, report_status
from vaxim.network import full_jitter_delay

from .download_errors import DownloadError
from .download_census import CensusDownloads
from .download_osm import OsmDownloads
from .download_healthcare import HealthcareDownloads

load_dotenv()

class DatasetDownloader(CensusDownloads, OsmDownloads, HealthcareDownloads):
    """Download and cache raw population-generation inputs."""

    NPS_URL = (
        "https://raw.githubusercontent.com/evonhoene/"
        "Population-Generation-for-Public-Health-ABMs/"
        "main/NPS_Dataset.xlsx"
    )
    ACS_BASE_URL = "https://api.census.gov/data/{year}/acs/acs5"
    ACS_PUMS_BASE_URL = "https://api.census.gov/data/{year}/acs/acs5/pums"
    CDC_COUNTY_URL = "https://data.cdc.gov/resource/8xkx-amqh.csv"
    LODES_BASE_URL = "https://lehd.ces.census.gov/data/lodes/LODES7"
    OVERPASS_URL = "https://overpass-api.de/api/interpreter"
    OVERPASS_URLS = (
        "https://overpass-api.de/api/interpreter",
        # An independent global instance.  Keeping this ahead of the
        # private.coffee mirror makes a transient failure at either service
        # less likely to stop a county-level candidate run.
        "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
        # The former overpass.kumi.systems service is now operated at this URL.
        "https://overpass.private.coffee/api/interpreter",
    )
    OVERPASS_RATE_LIMIT_COOLDOWN_SECONDS = 30
    NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
    NPPES_URL = "https://npiregistry.cms.hhs.gov/api/"
    HRSA_MUA_PERIMETER_URL = (
        "https://gisportal.hrsa.gov/server/rest/services/Shortage/"
        "MedicallyUnderservedAreas_FS/MapServer/0/query"
    )
    # Public ArcGIS Online snapshot used only when HRSA's live ArcGIS query
    # operation returns an error.  The hosted layer uses abbreviated field
    # names, which are normalized before its GeoJSON enters Vaxim's cache.
    HRSA_MUA_FALLBACK_URL = (
        "https://services6.arcgis.com/VUy2G8qE1g0VRkcr/arcgis/rest/services/"
        "MUA_SHP/FeatureServer/0/query"
    )
    HRSA_MUA_FALLBACK_SNAPSHOT_DATE = "2025-12-02"
    HRSA_MUA_CACHE_VERSION = "arcgis-fallback-v1"
    # Daily HRSA Health Center Service Delivery and Look-Alike Sites export.
    # It is a national file, so it is downloaded once and then filtered locally
    # for each county that Vaxim processes.
    HRSA_HEALTH_CENTER_SITES_URL = (
        "https://data.hrsa.gov/DataDownload/DD_Files/"
        "Health_Center_Service_Delivery_and_LookAlike_Sites.csv"
    )
    HEALTHCARE_INVENTORY_VERSION = "general-public-v2"
    RESIDENTIAL_BUILDING_INVENTORY_VERSION = "residential-buildings-v3"
    OVERTURE_HOUSING_INVENTORY_VERSION = "overture-housing-v1"
    NHTS_2017_CSV_URL = "https://nhts.ornl.gov/assets/2016/download/Csv.zip"
    NPPES_MAX_SKIP = 1000
    NPPES_PAGE_SIZE = 200
    _PERMANENT_VACCINATION_AMENITIES = {"pharmacy", "clinic", "doctors", "hospital"}
    _TEMPORARY_VACCINATION_AMENITIES = {
        "school", "library", "community_centre", "place_of_worship", "stadium",
        "townhall", "public_building", "civic", "social_centre",
    }

    STATE_FIPS = {
        "AL": "01", "AK": "02", "AZ": "04", "AR": "05", "CA": "06",
        "CO": "08", "CT": "09", "DE": "10", "DC": "11", "FL": "12",
        "GA": "13", "HI": "15", "ID": "16", "IL": "17", "IN": "18",
        "IA": "19", "KS": "20", "KY": "21", "LA": "22", "ME": "23",
        "MD": "24", "MA": "25", "MI": "26", "MN": "27", "MS": "28",
        "MO": "29", "MT": "30", "NE": "31", "NV": "32", "NH": "33",
        "NJ": "34", "NM": "35", "NY": "36", "NC": "37", "ND": "38",
        "OH": "39", "OK": "40", "OR": "41", "PA": "42", "RI": "44",
        "SC": "45", "SD": "46", "TN": "47", "TX": "48", "UT": "49",
        "VT": "50", "VA": "51", "WA": "53", "WV": "54", "WI": "55",
        "WY": "56",
    }

    # Only estimates used by SyntheticPopulationGenerator.  Requesting a
    # Census ``group(...)`` returns every estimate, margin of error, annotation,
    # and geography field in the group, most of which is never read.
    ACS_GROUP_VARIABLES = {
        "B01001": tuple(
            f"B01001_{number:03d}E"
            for number in (*range(7, 26), *range(31, 50))
        ),
        "B03002": ("B03002_001E", "B03002_003E", "B03002_004E", "B03002_012E"),
        "B15003": ("B15003_001E", *(f"B15003_{number:03d}E" for number in range(22, 26))),
        "B19001": tuple(f"B19001_{number:03d}E" for number in range(1, 18)),
        "B27001": tuple(
            f"B27001_{number:03d}E"
            for number in (10, 11, 13, 14, 16, 17, 19, 20, 22, 23, 25, 26, 28, 29,
                           38, 39, 41, 42, 44, 45, 47, 48, 50, 51, 53, 54, 56, 57)
        ),
        "B25001": ("B25001_001E",),
        "B25024": tuple(f"B25024_{number:03d}E" for number in range(1, 12)),
    }
    TIGERWEB_BASE_URL = (
        "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
        "tigerWMS_ACS{year}/MapServer"
    )

    def __init__(
        self,
        data_dir: str | Path = "data",
        *,
        census_api_key: str | None = None,
        timeout: float = 60.0,
        retries: int = 3,
        user_agent: str = "Vaxim-DatasetDownloader/1.0",
    ) -> None:
        if retries < 1:
            raise ValueError("retries must be at least 1")
        if timeout <= 0:
            raise ValueError("timeout must be positive")

        self.data_dir = Path(data_dir)
        self.web_data_dir = self.data_dir / "web"
        self.census_api_key = census_api_key or os.getenv("CENSUS_API_KEY")
        self.timeout = timeout
        self.retries = retries
        self.user_agent = user_agent

    def download_nps_survey(self, *, overwrite: bool = False) -> Path:
        """Download the de-identified nationally representative survey."""

        return self._download(
            self.NPS_URL,
            self.web_data_dir / "surveys" / "NPS_Dataset.xlsx",
            overwrite=overwrite,
        )

    def download_nhts_2017(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> dict[str, Path]:
        """Download the 2017 NHTS person and trip tables for mobility modeling.

        NHTS is released as one national public-use archive rather than a
        county endpoint. ``county`` and ``state`` identify the local mobility
        dataset being assembled; callers later select the appropriate NHTS
        CBSA when assigning donor diaries.
        """
        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        archive = self._download(
            self.NHTS_2017_CSV_URL,
            self.web_data_dir / "nhts" / "2017" / "Csv.zip",
            overwrite=overwrite,
        )
        destination_dir = self.web_data_dir / "nhts" / "2017" / safe_name
        people = destination_dir / "perpub.csv"
        trips = destination_dir / "trippub.csv"
        if all(self._is_cached(path, overwrite) for path in (people, trips)):
            return {"nhts_persons": people, "nhts_trips": trips}
        try:
            with zipfile.ZipFile(archive) as source:
                members = {Path(name).name.lower(): name for name in source.namelist()}
                selected = {"perpub.csv": people, "trippub.csv": trips}
                if not all(name in members for name in selected):
                    raise DownloadError("The 2017 NHTS CSV archive lacks perpub.csv or trippub.csv")
                destination_dir.mkdir(parents=True, exist_ok=True)
                for filename, destination in selected.items():
                    partial = destination.with_name(f"{destination.name}.part")
                    try:
                        with source.open(members[filename]) as input_handle, partial.open("wb") as output_handle:
                            shutil.copyfileobj(input_handle, output_handle, length=1024 * 1024)
                        if partial.stat().st_size == 0:
                            raise DownloadError(f"NHTS archive member {filename} was empty")
                        partial.replace(destination)
                    except Exception:
                        partial.unlink(missing_ok=True)
                        raise
        except (OSError, zipfile.BadZipFile) as exc:
            raise DownloadError(f"Could not extract 2017 NHTS CSV archive: {archive}") from exc
        return {"nhts_persons": people, "nhts_trips": trips}

    def download_weekly_mobility_inputs(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> dict[str, Path]:
        """Download NHTS and real OSM POIs required by the weekly scheduler."""
        state = self._normalize_state(state)
        if not county.strip():
            raise ValueError("county must not be empty")
        activity = self.download_osm_activity_locations(
            county=county, state=state, overwrite=overwrite
        )
        safe_name = self._safe_name(f"{county}_{state}")
        pois = self.web_data_dir / "mobility" / f"{safe_name}_pois.csv"
        if not self._is_cached(pois, overwrite):
            # Local import avoids coupling population-generation-only users to
            # mobility code unless they request this convenience method.
            from vaxim.mobility.weekly_trip_assignment import build_poi_catalog
            build_poi_catalog(activity, pois)
        return {
            **self.download_nhts_2017(county=county, state=state, overwrite=overwrite),
            "osm_activity_locations": activity,
            "mobility_pois": pois,
        }

    def download_mobility_poi_catalog(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Restore just the county mobility catalog without re-downloading NHTS."""
        state = self._normalize_state(state)
        if not county.strip():
            raise ValueError("county must not be empty")
        safe_name = self._safe_name(f"{county}_{state}")
        pois = self.web_data_dir / "mobility" / f"{safe_name}_pois.csv"
        if self._is_cached(pois, overwrite):
            return pois
        activity = self.download_osm_activity_locations(
            county=county, state=state, overwrite=overwrite,
        )
        # Local import keeps population-only users independent of mobility.
        from vaxim.mobility.weekly_trip_assignment import build_poi_catalog
        build_poi_catalog(activity, pois)
        return pois


    def download_cdc_county_vaccination(
        self,
        *,
        state: str = "VA",
        date: str = "2021-12-30",
        overwrite: bool = False,
    ) -> Path:
        """Download historical CDC county vaccination records as CSV."""

        state = state.upper()
        if not (len(state) == 2 and state.isalpha()):
            raise ValueError("state must be a two-letter postal abbreviation")
        try:
            calendar_date.fromisoformat(date)
        except ValueError as exc:
            raise ValueError("date must use YYYY-MM-DD format") from exc

        where = (
            f"recip_state='{state}' AND "
            f"date='{date}T00:00:00.000'"
        )
        query = urlencode({"$where": where, "$limit": 50000})
        destination = (
            self.web_data_dir
            / "vaccination"
            / f"cdc_county_vaccination_{state}_{date}.csv"
        )
        return self._download(
            f"{self.CDC_COUNTY_URL}?{query}",
            destination,
            overwrite=overwrite,
        )


    def download_all(
        self,
        *,
        county: str,
        state: str,
        state_fips: str | None = None,
        year: int = 2021,
        vaccination_date: str = "2021-12-30",
        include_osm: bool = True,
        include_overture: bool = True,
        include_pums: bool = True,
        include_lodes: bool = True,
        lodes_year: int | None = None,
        include_osm_activity: bool = False,
        overwrite: bool = False,
    ) -> dict[str, object]:
        """Download all raw inputs for ``county`` and ``state``.

        OSM buildings are automatically limited to the county administrative
        boundary. ACS/PUMS and LODES add role, commute, and insurance inputs
        used by later stages.
        All web downloads are stored under ``data/web``. That directory is
        reused across runs. ``overwrite=True`` refreshes only the requested
        source files; unrelated county inputs are never removed.
        """

        state = self._normalize_state(state)
        state_fips = state_fips or self.STATE_FIPS.get(state)
        if state_fips is None:
            raise ValueError(f"No Census FIPS code is known for state {state!r}")

        download_total = 4 + sum((include_osm, include_overture, include_pums, include_lodes, include_osm_activity))
        download_completed = 0

        def download_with_timing(
            name: str,
            download: Callable[[], object],
        ) -> object:
            nonlocal download_completed
            handled = report_progress("Downloading population data", download_completed, download_total)
            if not handled:
                print(f"Downloading {name}...", flush=True)
            started_at = time.perf_counter()
            result = download()
            elapsed = time.perf_counter() - started_at
            download_completed += 1
            report_progress("Downloading population data", download_completed, download_total)
            if not handled:
                print(f"Finished {name} in {elapsed:.2f} seconds.", flush=True)
            return result

        tract_geometry = download_with_timing(
            "Census tract geometries",
            lambda: self.download_census_tract_geometries(
                county=county,
                state=state,
                year=year,
                overwrite=overwrite,
            ),
        )
        county_fipses = (
            self._county_fips_from_acs(
                county=county,
                state_fips=state_fips,
                year=year,
            ),
        )

        results: dict[str, object] = {
            "nps": download_with_timing(
                "NPS survey", lambda: self.download_nps_survey(overwrite=overwrite)
            ),
            "acs": download_with_timing(
                "ACS tract groups",
                lambda: self.download_acs_tract_groups(
                    state_fips=state_fips,
                    year=year,
                    county_fipses=county_fipses,
                    overwrite=overwrite,
                ),
            ),
            "census_tract_geometries": tract_geometry,
            "cdc_county_vaccination": download_with_timing(
                "CDC county vaccination data",
                lambda: self.download_cdc_county_vaccination(
                    state=state,
                    date=vaccination_date,
                    overwrite=overwrite,
                ),
            ),
        }
        if include_osm:
            results["osm_residential_buildings"] = download_with_timing(
                "OSM residential buildings",
                lambda: self.download_osm_residential_buildings(
                    county=county,
                    state=state,
                    overwrite=overwrite,
                ),
            )
        if include_overture:
            results["overture_housing_locations"] = download_with_timing(
                "Overture building and address locations",
                lambda: self._download_housing_locations_with_fallback(
                    county=county, state=state, overwrite=overwrite
                ),
            )
        if include_pums:
            results["acs_pums"] = download_with_timing(
                "ACS PUMS data",
                lambda: self.download_acs_pums(
                    state_fips=state_fips,
                    year=year,
                    overwrite=overwrite,
                ),
            )
        if include_lodes:
            results["lodes"] = download_with_timing(
                "LODES data",
                lambda: self.download_lodes(
                    state=state,
                    year=lodes_year,
                    overwrite=overwrite,
                ),
            )
        if include_osm_activity:
            results["osm_activity_locations"] = download_with_timing(
                "OSM activity locations",
                lambda: self.download_osm_activity_locations(
                    county=county,
                    state=state,
                    overwrite=overwrite,
                ),
            )
        return results

    def _download_housing_locations_with_fallback(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool,
    ) -> dict[str, Path] | Path:
        """Prefer Overture housing geometry, with OSM as a usable fallback.

        The population generator already understands both inventories.  OSM is
        only used when the preferred Overture client cannot run (for example,
        when a Windows application-control policy blocks PyArrow's native
        dataset extension), so healthy installations keep their current path.
        """

        try:
            return self.download_overture_housing_locations(
                county=county, state=state, overwrite=overwrite
            )
        except DownloadError as overture_error:
            print(
                "Overture housing download failed; falling back to the "
                "county-bounded OSM building inventory.",
                flush=True,
            )
            try:
                return self.download_osm_residential_buildings(
                    county=county, state=state, overwrite=overwrite
                )
            except Exception as osm_error:
                raise DownloadError(
                    "Overture housing download failed and the OSM residential "
                    f"building fallback also failed. Overture: {overture_error}; "
                    f"OSM fallback: {osm_error}"
                ) from osm_error


    def _resolve_osm_boundary_filter(
        self,
        county: str,
        state: str,
        *,
        overwrite: bool,
    ) -> str:
        """Resolve a US county/state to an Overpass area or polygon filter."""

        county_results = self._query_nominatim(
            f"{county}, {state}, United States",
            cache_name=f"{county}_{state}_boundary",
            overwrite=overwrite,
        )
        _, filter_ = self._boundary_filter_from_results(county_results)
        if filter_:
            return filter_

        bbox_filter = self._bbox_filter_from_results(county_results)
        if bbox_filter:
            return bbox_filter

        raise DownloadError(f"Could not find an OSM boundary for {county}, {state}")

    def _require_census_api_key(self) -> None:
        if not self.census_api_key:
            raise ValueError(
                "A Census API key is required. Pass census_api_key=... or set "
                "CENSUS_API_KEY."
            )

    @staticmethod
    def _validate_state_fips(state_fips: str) -> None:
        if not (state_fips.isdigit() and len(state_fips) == 2):
            raise ValueError("state_fips must be a two-digit string")

    @staticmethod
    def _normalize_county_fipses(
        county_fipses: Iterable[str] | None,
    ) -> tuple[str, ...]:
        if county_fipses is None:
            return ()
        normalized = tuple(sorted({str(value).zfill(3) for value in county_fipses}))
        if any(not value.isdigit() or len(value) != 3 for value in normalized):
            raise ValueError("county_fipses must contain three-digit county FIPS codes")
        return normalized

    def _county_fips_from_acs(
        self,
        *,
        county: str,
        state_fips: str,
        year: int,
    ) -> str:
        """Resolve a county name to its unique Census county FIPS code."""

        self._require_census_api_key()
        query = urlencode(
            {
                "get": "NAME",
                "for": "county:*",
                "in": f"state:{state_fips}",
                "key": self.census_api_key,
            }
        )
        payload = self._request_json(
            f"{self.ACS_BASE_URL.format(year=year)}?{query}"
        )
        if not isinstance(payload, list) or len(payload) < 2:
            raise DownloadError("Unexpected Census county geography response")
        header = payload[0]
        if not isinstance(header, list):
            raise DownloadError("Malformed Census county geography response")
        rows = [
            dict(zip(header, values))
            for values in payload[1:]
            if isinstance(values, list)
        ]

        def normalized(value: str) -> str:
            value = value.split(",", 1)[0].casefold().replace("city of ", "")
            value = re.sub(
                r"\b(county|parish|borough|municipality|census area|city)\b",
                "",
                value,
            )
            return re.sub(r"[^a-z0-9]+", "", value)

        wanted = normalized(county)
        matches = [row for row in rows if normalized(str(row.get("NAME", ""))) == wanted]
        if len(matches) != 1:
            names = [str(row.get("NAME", "")) for row in matches]
            raise DownloadError(
                f"Could not uniquely match county {county!r} in the Census API: {names}"
            )
        county_fips = str(matches[0].get("county", "")).zfill(3)
        if not county_fips.isdigit() or len(county_fips) != 3:
            raise DownloadError("Census county response omitted a valid county FIPS code")
        return county_fips

    @staticmethod
    def _county_fipses_from_tract_geojson(path: Path) -> tuple[str, ...]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DownloadError(f"Could not read tract geography from {path}") from exc
        features = payload.get("features", []) if isinstance(payload, dict) else []
        counties = {
            str(properties.get("COUNTY", "")).zfill(3)
            for feature in features
            if isinstance(feature, dict)
            and isinstance((properties := feature.get("properties")), dict)
            and str(properties.get("COUNTY", "")).isdigit()
        }
        if not counties:
            raise DownloadError(f"Tract geography has no county FIPS codes: {path}")
        return tuple(sorted(counties))

    @staticmethod
    def _normalize_state(state: str) -> str:
        state = state.strip().upper()
        if len(state) != 2 or not state.isalpha():
            raise ValueError("state must be a two-letter postal abbreviation")
        return state

    @staticmethod
    def _safe_name(name: str) -> str:
        return "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in name.strip()
        ).strip("_")

    @staticmethod
    def _geojson_to_overpass_poly(geojson: object) -> str | None:
        """Convert a GeoJSON polygon into an Overpass `poly` expression."""

        if not isinstance(geojson, dict):
            return None

        geometry_type = geojson.get("type")
        coordinates = geojson.get("coordinates")
        if geometry_type == "Polygon" and coordinates:
            ring = coordinates[0]
        elif geometry_type == "MultiPolygon" and coordinates:
            first_polygon = coordinates[0]
            ring = first_polygon[0] if first_polygon else None
        else:
            return None

        if not ring:
            return None

        try:
            return " ".join(f"{lat} {lon}" for lon, lat in ring)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _geojson_to_esri_polygon(geojson: object) -> dict[str, object] | None:
        """Convert a GeoJSON county Polygon/MultiPolygon to ArcGIS REST rings."""

        if not isinstance(geojson, dict):
            return None
        geometry_type = geojson.get("type")
        coordinates = geojson.get("coordinates")
        if geometry_type == "Polygon" and isinstance(coordinates, list):
            polygons = [coordinates]
        elif geometry_type == "MultiPolygon" and isinstance(coordinates, list):
            polygons = coordinates
        else:
            return None
        rings: list[object] = []
        for polygon in polygons:
            if not isinstance(polygon, list):
                return None
            for ring in polygon:
                if not isinstance(ring, list) or len(ring) < 4:
                    return None
                rings.append(ring)
        return {"rings": rings, "spatialReference": {"wkid": 4326}} if rings else None

    def _query_nominatim(
        self,
        query: str,
        *,
        cache_name: str,
        overwrite: bool,
    ) -> list[dict[str, object]]:
        """Fetch and parse a Nominatim search response."""

        query_string = urlencode(
            {
                "q": query,
                "format": "jsonv2",
                "limit": 5,
                "countrycodes": "us",
                "addressdetails": 1,
                "polygon_geojson": 1,
                "dedupe": 0,
            }
        )
        metadata_path = self.web_data_dir / "osm" / f"{self._safe_name(cache_name)}.json"
        metadata_path = self._download(
            f"{self.NOMINATIM_URL}?{query_string}",
            metadata_path,
            overwrite=overwrite,
        )
        try:
            parsed = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise DownloadError(f"Could not parse OSM search results for {query}") from exc
        if not isinstance(parsed, list):
            raise DownloadError(f"Unexpected OSM search response for {query}")
        return parsed

    def _boundary_filter_from_results(
        self,
        results: list[dict[str, object]],
    ) -> tuple[str | None, str | None]:
        """Return a county hint and the best boundary filter from results."""

        county_name = None
        for result in results:
            address = result.get("address")
            if isinstance(address, dict) and county_name is None:
                county_value = address.get("county")
                if isinstance(county_value, str) and county_value.strip():
                    county_name = county_value.strip()

            osm_type = result.get("osm_type")
            if osm_type == "relation":
                osm_id = int(result["osm_id"])
                return county_name, f"(area:{3_600_000_000 + osm_id})"
            if osm_type == "way":
                osm_id = int(result["osm_id"])
                return county_name, f"(area:{2_400_000_000 + osm_id})"

            poly = self._geojson_to_overpass_poly(result.get("geojson"))
            if poly:
                return county_name, f'(poly:"{poly}")'

        return county_name, None

    @staticmethod
    def _bbox_filter_from_results(results: list[dict[str, object]]) -> str | None:
        """Extract a bounding-box filter from the first usable search result."""

        for result in results:
            bbox_filter = DatasetDownloader._bbox_filter_from_result(result)
            if bbox_filter:
                return bbox_filter
        return None

    @staticmethod
    def _bbox_filter_from_result(result: dict[str, object]) -> str | None:
        """Convert a Nominatim bounding box into an Overpass bbox filter."""

        bbox = result.get("boundingbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            return None
        try:
            south, north, west, east = (float(value) for value in bbox)
        except (TypeError, ValueError):
            return None
        return f"({south},{west},{north},{east})"

    @staticmethod
    def _bounding_box_from_results(results: list[dict[str, object]]) -> tuple[float, float, float, float] | None:
        """Return ``(south, west, north, east)`` from the first valid result."""

        for result in results:
            bbox = result.get("boundingbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                continue
            try:
                south, north, west, east = (float(value) for value in bbox)
            except (TypeError, ValueError):
                continue
            if -90 <= south < north <= 90 and -180 <= west < east <= 180:
                return south, west, north, east
        return None

    @staticmethod
    def _edge_intersects_bounds(
        first: tuple[float, float],
        second: tuple[float, float],
        bounds: tuple[float, float, float, float],
    ) -> bool:
        """Conservatively retain an OSM segment whose envelope meets a bbox."""

        south, west, north, east = bounds
        return not (
            max(first[0], second[0]) < south
            or min(first[0], second[0]) > north
            or max(first[1], second[1]) < west
            or min(first[1], second[1]) > east
        )

    @staticmethod
    def _haversine_km(first: tuple[float, float], second: tuple[float, float]) -> float:
        """Return the great-circle distance between two ``(latitude, longitude)`` points."""

        latitude_a, longitude_a, latitude_b, longitude_b = map(math.radians, (*first, *second))
        value = math.sin((latitude_b - latitude_a) / 2) ** 2
        value += math.cos(latitude_a) * math.cos(latitude_b) * math.sin((longitude_b - longitude_a) / 2) ** 2
        return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(value)))

    def _download_acs_tract_group(
        self,
        *,
        state_fips: str,
        year: int,
        group: str,
        variables: Iterable[str] | None,
        county_fipses: tuple[str, ...],
        destination: Path,
        overwrite: bool,
    ) -> Path:
        """Fetch selected ACS estimates, combining the relevant county results.

        A city can cross county borders, so one county-scoped Census request is
        made for every county present in its tract-geometry envelope.  The
        resulting JSON remains in the normal Census tabular response format.
        """

        if self._is_cached(destination, overwrite):
            return destination
        counties = county_fipses or ("*",)
        header: list[object] | None = None
        rows: list[object] = []
        for county_fips in counties:
            selected_fields = (
                ",".join(("NAME", *variables))
                if variables is not None
                else f"NAME,group({group})"
            )
            query = urlencode(
                {
                    "get": selected_fields,
                    "for": "tract:*",
                    "in": f"state:{state_fips} county:{county_fips}",
                    "key": self.census_api_key,
                }
            )
            url = f"{self.ACS_BASE_URL.format(year=year)}?{query}"
            payload = self._request_json(url)
            if not isinstance(payload, list) or not payload:
                raise DownloadError(f"Unexpected ACS response for group {group}")
            page_header, *page_rows = payload
            if not isinstance(page_header, list):
                raise DownloadError(f"Malformed ACS header for group {group}")
            if header is None:
                header = page_header
            elif page_header != header:
                raise DownloadError(f"ACS headers differed between counties for group {group}")
            rows.extend(page_rows)

        if header is None:
            raise DownloadError(f"ACS returned no response for group {group}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            partial.write_text(json.dumps([header, *rows]), encoding="utf-8")
            if partial.stat().st_size == 0:
                raise DownloadError(f"Downloaded an empty ACS response for group {group}")
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            if destination.is_file() and destination.stat().st_size > 0:
                report_status(f"Using cached dataset {destination.name}; source is unavailable.")
                return destination
            raise
        return destination

    def _download(
        self,
        url: str,
        destination: Path,
        *,
        overwrite: bool,
    ) -> Path:
        if self._is_cached(destination, overwrite):
            return destination

        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        last_error: Exception | None = None

        for attempt in range(1, self.retries + 1):
            try:
                request = Request(url, headers={"User-Agent": self.user_agent})
                with urlopen(request, timeout=self.timeout) as response:
                    self._copy_response(response, partial)
                if partial.stat().st_size == 0:
                    raise DownloadError(f"Downloaded an empty file from {url}")
                partial.replace(destination)
                return destination
            except (HTTPError, URLError, OSError, DownloadError) as exc:
                last_error = exc
                partial.unlink(missing_ok=True)
                # Preserve a prior validated download when an explicit refresh
                # encounters an unavailable source.  The caller can still see
                # that it is reusing cache through the normal progress output.
                if destination.is_file() and destination.stat().st_size > 0:
                    report_status(f"Using cached dataset {destination.name}; source is unavailable.")
                    return destination
                if isinstance(exc, HTTPError) and exc.code == 429:
                    break
                if attempt < self.retries:
                    time.sleep(full_jitter_delay(attempt))

        raise DownloadError(
            f"Failed to download {self._redact_url(url)} after {self.retries} attempts: "
            f"{last_error}"
        ) from last_error

    def _download_paginated_json(
        self,
        url: str,
        destination: Path,
        *,
        overwrite: bool,
    ) -> Path:
        if self._is_cached(destination, overwrite):
            return destination

        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        records: list[object] = []
        next_url: str | None = url
        seen_urls: set[str] = set()
        try:
            while next_url:
                if next_url in seen_urls:
                    raise DownloadError("Paginated API repeated a page URL")
                seen_urls.add(next_url)
                page = self._request_json(next_url)
                if not isinstance(page, dict) or not isinstance(page.get("results"), list):
                    raise DownloadError(
                        f"Unexpected paginated response from {self._redact_url(next_url)}"
                    )
                records.extend(page["results"])
                next_value = page.get("next")
                next_url = next_value if isinstance(next_value, str) and next_value else None

            payload = {
                "count": len(records),
                "source_url": self._redact_url(url),
                "results": records,
            }
            partial.write_text(json.dumps(payload), encoding="utf-8")
            if partial.stat().st_size == 0:
                raise DownloadError(f"Downloaded an empty response from {url}")
            partial.replace(destination)
            return destination
        except Exception:
            partial.unlink(missing_ok=True)
            if destination.is_file() and destination.stat().st_size > 0:
                report_status(f"Using cached dataset {destination.name}; source is unavailable.")
                return destination
            raise

    def _request_overpass_json(self, query: str) -> object:
        """Request an Overpass query by POST with a long timeout and mirror fallback."""
        errors: list[str] = []
        for endpoint in self.OVERPASS_URLS:
            try:
                # POST avoids URL-length and intermediary-cache limits on larger
                # Overpass queries.  It is also the request method recommended by
                # the maintained Private.coffee mirror.
                return self._request_json(endpoint, timeout=300, form={"data": query})
            except DownloadError as exc:
                errors.append(f"{endpoint}: {exc}")
        raise DownloadError(
            "All Overpass endpoints failed: " + " | ".join(errors)
        ) from None

    def _request_json(
        self,
        url: str,
        *,
        timeout: float | None = None,
        form: Mapping[str, str] | None = None,
    ) -> object:
        last_error: Exception | None = None
        body = urlencode(form).encode("utf-8") if form is not None else None
        headers = {"User-Agent": self.user_agent}
        if body is not None:
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        for attempt in range(1, self.retries + 1):
            try:
                request = Request(url, data=body, headers=headers)
                with urlopen(request, timeout=timeout or self.timeout) as response:
                    return json.load(response)
            except (HTTPError, URLError, OSError, json.JSONDecodeError) as exc:
                last_error = exc
                # A rate-limited endpoint must not consume the retry budget.
                # The caller can select an equivalent mirror immediately.
                if isinstance(exc, HTTPError) and exc.code == 429:
                    break
                if attempt < self.retries:
                    # Short transport/server errors use jittered exponential
                    # backoff; 429 is handled above by mirror failover.
                    delay = full_jitter_delay(attempt)
                    time.sleep(delay)
        raise DownloadError(
            f"Failed to download {self._redact_url(url)} after "
            f"{self.retries} attempts: {last_error}"
        ) from last_error

    def _latest_lodes_year(
        self,
        state: str,
        *,
        segment: str,
        job_type: str,
    ) -> int:
        """Return the newest year for which all core LODES files exist."""

        for year in range(calendar_date.today().year - 1, 2001, -1):
            root = f"{self.LODES_BASE_URL}/{state}"
            urls = (
                f"{root}/od/{state}_od_main_{job_type}_{year}.csv.gz",
                f"{root}/rac/{state}_rac_{segment}_{job_type}_{year}.csv.gz",
                f"{root}/wac/{state}_wac_{segment}_{job_type}_{year}.csv.gz",
            )
            if all(self._url_exists(url) for url in urls):
                return year
        raise DownloadError(f"No LODES files were found for state {state.upper()}")

    def _url_exists(self, url: str) -> bool:
        request = Request(
            url,
            headers={"User-Agent": self.user_agent},
            method="HEAD",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return 200 <= response.status < 400
        except HTTPError as exc:
            if exc.code == 404:
                return False
            raise DownloadError(
                f"Could not check {self._redact_url(url)}: HTTP {exc.code}"
            ) from exc
        except (URLError, OSError) as exc:
            raise DownloadError(
                f"Could not check {self._redact_url(url)}: {exc}"
            ) from exc

    @staticmethod
    def _redact_url(url: str) -> str:
        return re.sub(r"([?&]key=)[^&]+", r"\1REDACTED", url)

    @staticmethod
    def _copy_response(response: BinaryIO, destination: Path) -> None:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)

    @staticmethod
    def _is_cached(destination: Path, overwrite: bool) -> bool:
        return not overwrite and destination.is_file() and destination.stat().st_size > 0

    def _residential_buildings_cached(
        self, destination: Path, manifest: Path, overwrite: bool
    ) -> bool:
        """Return whether the cached OSM inventory uses the current query."""
        if not self._is_cached(destination, overwrite) or not manifest.is_file():
            return False
        try:
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            isinstance(metadata, dict)
            and metadata.get("version") == self.RESIDENTIAL_BUILDING_INVENTORY_VERSION
        )

    def _overture_housing_cached(
        self, paths: Mapping[str, Path], manifest: Path, overwrite: bool
    ) -> bool:
        if overwrite or not manifest.is_file() or not all(
            path.is_file() and path.stat().st_size > 0 for path in paths.values()
        ):
            return False
        try:
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return (
            isinstance(metadata, dict)
            and metadata.get("version") == self.OVERTURE_HOUSING_INVENTORY_VERSION
        )

    @staticmethod
    def _print_progress(label: str, current: int, total: int | None) -> None:
        """Emit a dependency-free progress bar suitable for the batch runner."""
        if report_progress(label, current, total):
            return
        if total and total > 0:
            fraction = min(current / total, 1.0)
            width = 24
            bar = "#" * round(width * fraction) + "-" * (width - round(width * fraction))
            suffix = f"{current:,}/{total:,} ({fraction:.0%})"
        else:
            width = 24
            filled = min((current // 200) % (width + 1), width)
            bar = "#" * filled + "-" * (width - filled)
            suffix = f"{current:,} records"
        end = "\n" if total is not None and current >= total else "\r"
        print(f"{label}: [{bar}] {suffix}", end=end, flush=True)


def main() -> None:
    """Download or refresh population inputs for one county."""
    parser = argparse.ArgumentParser(description="Download Vaxim county population inputs.")
    parser.add_argument("--county", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--year", type=int, default=2021)
    parser.add_argument("--refresh", action="store_true", help="Refresh requested inputs without deleting other counties' files")
    parser.add_argument("--include-activity", action="store_true")
    args = parser.parse_args()
    paths = DatasetDownloader(args.data_dir).download_all(
        county=args.county, state=args.state, year=args.year,
        overwrite=args.refresh, include_osm=False,
        include_osm_activity=args.include_activity,
    )
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
