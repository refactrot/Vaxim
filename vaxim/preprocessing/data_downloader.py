"""Download the raw public datasets used by Vaxim population generation."""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import date as calendar_date
from pathlib import Path
from typing import BinaryIO, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from dotenv import load_dotenv

load_dotenv()

class DownloadError(RuntimeError):
    """Raised when a dataset cannot be downloaded after all retry attempts."""


class DatasetDownloader:
    """Download and cache raw population-generation inputs."""

    NPS_URL = (
        "https://raw.githubusercontent.com/evonhoene/"
        "Population-Generation-for-Public-Health-ABMs/"
        "main/NPS_Dataset.xlsx"
    )
    HPS_BASE_URL = (
        "https://www2.census.gov/programs-surveys/demo/datasets/hhp/"
        "{year}/wk{week_number}/HPS_Week{week_label}_PUF_CSV.zip"
    )
    ACS_BASE_URL = "https://api.census.gov/data/{year}/acs/acs5"
    CDC_COUNTY_URL = "https://data.cdc.gov/resource/8xkx-amqh.csv"
    OVERPASS_URL = "https://overpass-api.de/api/interpreter"
    NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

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

    DEFAULT_ACS_GROUPS = ("B01001", "B03002", "B15003", "B19001")

    def __init__(
        self,
        data_dir: str | Path = "data",
        *,
        timeout: float = 60.0,
        retries: int = 3,
        user_agent: str = "Vaxim-DatasetDownloader/1.0",
    ) -> None:
        if retries < 1:
            raise ValueError("retries must be at least 1")
        if timeout <= 0:
            raise ValueError("timeout must be positive")

        self.data_dir = Path(data_dir)
        self.census_api_key = os.getenv("CENSUS_API_KEY")
        self.timeout = timeout
        self.retries = retries
        self.user_agent = user_agent

    def download_nps_survey(self, *, overwrite: bool = False) -> Path:
        """Download the de-identified nationally representative survey."""

        return self._download(
            self.NPS_URL,
            self.data_dir / "surveys" / "NPS_Dataset.xlsx",
            overwrite=overwrite,
        )

    def download_hps_week(
        self,
        week_number: int,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Download a Census Household Pulse Survey CSV archive by week."""

        self._validate_hps_week_number(week_number)

        year = 2020 if week_number <= 20 else 2021 if week_number <= 40 else 2022
        week_label = f"{week_number:02d}"
        destination = self.data_dir / "surveys" / f"HPS_Week{week_label}_PUF_CSV.zip"
        if self._is_cached(destination, overwrite):
            return destination

        url = self.HPS_BASE_URL.format(
            year=year,
            week_number=week_number,
            week_label=week_label,
        )
        return self._download(url, destination, overwrite=overwrite)

    def download_hps_week_41(self, *, overwrite: bool = False) -> Path:
        """Backward-compatible wrapper for Week 41 downloads."""

        return self.download_hps_week(41, overwrite=overwrite)

    def download_acs_tract_groups(
        self,
        *,
        state_fips: str = "51",
        year: int = 2021,
        groups: Iterable[str] = DEFAULT_ACS_GROUPS,
        overwrite: bool = False,
    ) -> dict[str, Path]:
        """Download ACS five-year tract estimates, one JSON file per table.

        The defaults collect sex-by-age, race/ethnicity, educational
        attainment, and household income. The raw detailed tables are retained
        so a later preprocessing stage can construct consistent IPF marginals.
        """

        if not self.census_api_key:
            raise ValueError(
                "A Census API key is required. Pass census_api_key=... or set "
                "CENSUS_API_KEY."
            )
        if not (state_fips.isdigit() and len(state_fips) == 2):
            raise ValueError("state_fips must be a two-digit string")

        normalized_groups = tuple(dict.fromkeys(group.upper() for group in groups))
        if not normalized_groups:
            raise ValueError("groups must contain at least one ACS table group")

        output_dir = self.data_dir / "acs" / str(year) / f"state_{state_fips}"
        results: dict[str, Path] = {}
        for group in normalized_groups:
            if not group.isalnum():
                raise ValueError(f"Invalid ACS group name: {group!r}")
            query = urlencode(
                {
                    "get": f"NAME,group({group})",
                    "for": "tract:*",
                    "in": f"state:{state_fips} county:*",
                    "key": self.census_api_key,
                }
            )
            url = f"{self.ACS_BASE_URL.format(year=year)}?{query}"
            destination = output_dir / f"acs5_{year}_{state_fips}_{group}.json"
            results[group] = self._download(
                url, destination, overwrite=overwrite
            )
        return results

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
            self.data_dir
            / "vaccination"
            / f"cdc_county_vaccination_{state}_{date}.csv"
        )
        return self._download(
            f"{self.CDC_COUNTY_URL}?{query}",
            destination,
            overwrite=overwrite,
        )

    def download_osm_residential_buildings(
        self,
        *,
        city: str | None = None,
        state: str | None = None,
        south: float | None = None,
        west: float | None = None,
        north: float | None = None,
        east: float | None = None,
        area_name: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Download residential OSM buildings inside a city's OSM boundary.

        ``city`` and ``state`` are the preferred inputs. The legacy bounding
        box arguments remain supported for callers that already have a box,
        but a box is an approximation and does not follow the city boundary.
        """

        if city is not None or state is not None:
            if not city or not state:
                raise ValueError("city and state must be provided together")
            state = self._normalize_state(state)
            safe_name = self._safe_name(f"{city}_{state}")
            destination = self.data_dir / "osm" / f"{safe_name}_residential_buildings.osm.json"
            if self._is_cached(destination, overwrite):
                return destination
            area_filter = self._resolve_osm_boundary_filter(
                city, state, overwrite=overwrite
            )
        else:
            if None in (south, west, north, east, area_name):
                raise ValueError("provide city and state, or a complete legacy bounding box")
            if not (-90 <= south < north <= 90):
                raise ValueError("latitude bounds must satisfy -90 <= south < north <= 90")
            if not (-180 <= west < east <= 180):
                raise ValueError("longitude bounds must satisfy -180 <= west < east <= 180")
            safe_name = self._safe_name(area_name)
            area_filter = f"({south},{west},{north},{east})"

        if not safe_name:
            raise ValueError("area_name must contain at least one letter or number")

        building_types = "house|residential|apartments|detached|semidetached_house|terrace"
        query = (
            "[out:json][timeout:180];("
            f'way["building"~"^({building_types})$"]{area_filter};'
            f'relation["building"~"^({building_types})$"]{area_filter};'
            ");out body;>;out skel qt;"
        )
        url = f"{self.OVERPASS_URL}?{urlencode({'data': query})}"
        return self._download(
            url,
            self.data_dir / "osm" / f"{safe_name}_residential_buildings.osm.json",
            overwrite=overwrite,
        )

    def download_all(
        self,
        *,
        city: str,
        state: str,
        state_fips: str | None = None,
        year: int = 2021,
        vaccination_date: str = "2021-12-30",
        include_hps: bool = True,
        hps_week_number: int = 41,
        include_osm: bool = True,
        overwrite: bool = False,
    ) -> dict[str, object]:
        """Download all raw inputs for ``city`` and ``state``.

        OSM buildings are automatically limited to the city's administrative
        boundary. ACS and CDC sources remain state/county-granularity inputs.
        """

        self._clear_data_dir()
        state = self._normalize_state(state)
        self._validate_hps_week_number(hps_week_number)
        state_fips = state_fips or self.STATE_FIPS.get(state)
        if state_fips is None:
            raise ValueError(f"No Census FIPS code is known for state {state!r}")

        results: dict[str, object] = {
            "nps": self.download_nps_survey(overwrite=overwrite),
            "acs": self.download_acs_tract_groups(
                state_fips=state_fips,
                year=year,
                overwrite=overwrite,
            ),
            "cdc_county_vaccination": self.download_cdc_county_vaccination(
                state=state,
                date=vaccination_date,
                overwrite=overwrite,
            ),
        }
        if include_hps:
            results[f"hps_week_{hps_week_number}"] = self.download_hps_week(
                hps_week_number,
                overwrite=overwrite,
            )
        if include_osm:
            results["osm_residential_buildings"] = (
                self.download_osm_residential_buildings(
                    city=city,
                    state=state,
                    overwrite=overwrite,
                )
            )
        return results

    def _resolve_osm_boundary_filter(
        self,
        city: str,
        state: str,
        *,
        overwrite: bool,
    ) -> str:
        """Resolve a US city/state to an Overpass area or polygon filter."""

        city_results = self._query_nominatim(
            f"{city}, {state}, United States",
            cache_name=f"{city}_{state}_boundary",
            overwrite=overwrite,
        )
        county_name, filter_ = self._boundary_filter_from_results(city_results)
        if filter_:
            return filter_

        if county_name:
            county_results = self._query_nominatim(
                f"{county_name}, {state}, United States",
                cache_name=f"{city}_{state}_county_boundary",
                overwrite=overwrite,
            )
            _, filter_ = self._boundary_filter_from_results(county_results)
            if filter_:
                return filter_

        bbox_filter = self._bbox_filter_from_results(city_results)
        if bbox_filter:
            return bbox_filter

        raise DownloadError(f"Could not find an OSM boundary for {city}, {state}")

    def _clear_data_dir(self) -> None:
        """Remove all existing cached outputs under the configured data dir."""

        if not self.data_dir.exists():
            return

        resolved_data_dir = self.data_dir.resolve()
        for child in self.data_dir.iterdir():
            resolved_child = child.resolve()
            if resolved_child == resolved_data_dir:
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()

    @staticmethod
    def _normalize_state(state: str) -> str:
        state = state.strip().upper()
        if len(state) != 2 or not state.isalpha():
            raise ValueError("state must be a two-letter postal abbreviation")
        return state

    @staticmethod
    def _validate_hps_week_number(week_number: int) -> None:
        if not 1 <= week_number <= 42:
            raise ValueError("week_number must be between 1 and 42")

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
        metadata_path = self.data_dir / "osm" / f"{self._safe_name(cache_name)}.json"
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
                if attempt < self.retries:
                    time.sleep(min(2 ** (attempt - 1), 4))

        raise DownloadError(
            f"Failed to download {url} after {self.retries} attempts: "
            f"{last_error}"
        ) from last_error

    @staticmethod
    def _copy_response(response: BinaryIO, destination: Path) -> None:
        with destination.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)

    @staticmethod
    def _is_cached(destination: Path, overwrite: bool) -> bool:
        return not overwrite and destination.is_file() and destination.stat().st_size > 0
