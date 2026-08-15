"""Download the raw public datasets used by Vaxim population generation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from datetime import date as calendar_date
from pathlib import Path
from typing import BinaryIO, Callable, Iterable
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
    ACS_PUMS_BASE_URL = "https://api.census.gov/data/{year}/acs/acs5/pums"
    CDC_COUNTY_URL = "https://data.cdc.gov/resource/8xkx-amqh.csv"
    CDC_PLACES_TRACT_URL = "https://data.cdc.gov/resource/yjkw-uj5s.csv"
    CCD_DIRECTORY_URL = (
        "https://educationdata.urban.org/api/v1/schools/ccd/directory/{year}/"
    )
    LODES_BASE_URL = "https://lehd.ces.census.gov/data/lodes/LODES7"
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

    DEFAULT_ACS_GROUPS = (
        "B01001",  # sex by age
        "B03002",  # race and Hispanic origin
        "B11001",  # household type
        "B14001",  # school enrollment and level
        "B15003",  # educational attainment
        "B19001",  # household income
        "B23025",  # employment status
        "B25024",  # units in structure
        "B25032",  # tenure by units in structure
        "B27001",  # health insurance by sex and age
    )
    DEFAULT_PUMS_VARIABLES = (
        "SERIALNO",
        "SPORDER",
        "PWGTP",
        "HINCP",
        "PUMA",
        "AGEP",
        "SEX",
        "RELSHIPP",
        "ESR",
        "COW",
        "OCCP",
        "INDP",
        "SCH",
        "SCHG",
        "HICOV",
        "PRIVCOV",
        "PUBCOV",
        "JWTRNS",
        "JWMNP",
    )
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
        destination = self.web_data_dir / "surveys" / f"HPS_Week{week_label}_PUF_CSV.zip"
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

        self._require_census_api_key()
        self._validate_state_fips(state_fips)

        normalized_groups = tuple(dict.fromkeys(group.upper() for group in groups))
        if not normalized_groups:
            raise ValueError("groups must contain at least one ACS table group")

        output_dir = self.web_data_dir / "acs" / str(year) / f"state_{state_fips}"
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

    def download_acs_pums(
        self,
        *,
        state_fips: str = "51",
        year: int = 2021,
        variables: Iterable[str] = DEFAULT_PUMS_VARIABLES,
        overwrite: bool = False,
    ) -> Path:
        """Download ACS five-year person microdata for household and role synthesis.

        The default fields retain the PUMS household serial/person number,
        employment and school status, occupation, commute, and insurance
        variables needed to derive ``home_id``, role, and health coverage.
        PUMS geography is no finer than a Public Use Microdata Area (PUMA).
        """

        self._require_census_api_key()
        self._validate_state_fips(state_fips)
        normalized = tuple(dict.fromkeys(variable.strip().upper() for variable in variables))
        if not normalized:
            raise ValueError("variables must contain at least one PUMS variable")
        if len(normalized) > 49:
            raise ValueError("variables may contain at most 49 fields")
        if any(not variable.replace("_", "").isalnum() for variable in normalized):
            raise ValueError("PUMS variable names must be alphanumeric or underscores")

        query = urlencode(
            {
                "get": ",".join(normalized),
                "for": f"state:{state_fips}",
                "key": self.census_api_key,
            }
        )
        default_variables = tuple(self.DEFAULT_PUMS_VARIABLES)
        suffix = ""
        if normalized != default_variables:
            digest = hashlib.sha256(",".join(normalized).encode("ascii")).hexdigest()[:12]
            suffix = f"_selected_{digest}"
        destination = (
            self.web_data_dir
            / "pums"
            / str(year)
            / f"acs5_pums_{year}_state_{state_fips}{suffix}.json"
        )
        return self._download(
            f"{self.ACS_PUMS_BASE_URL.format(year=year)}?{query}",
            destination,
            overwrite=overwrite,
        )

    def download_census_tract_geometries(
        self,
        *,
        city: str,
        state: str,
        year: int = 2021,
        overwrite: bool = False,
    ) -> Path:
        """Download Census tract GeoJSON intersecting a city's bounding box.

        The exact city polygon is retained in the companion Nominatim cache.
        Population generation performs the final polygon intersection locally,
        so the downloaded tract set may safely include nearby tracts.
        """

        if not city.strip():
            raise ValueError("city must not be empty")
        state = self._normalize_state(state)
        if year < 2005:
            raise ValueError("year must be an ACS five-year release year")
        safe_name = self._safe_name(f"{city}_{state}")
        destination = (
            self.web_data_dir
            / "geography"
            / str(year)
            / f"{safe_name}_tracts.geojson"
        )
        if self._is_cached(destination, overwrite):
            return destination

        results = self._query_nominatim(
            f"{city}, {state}, United States",
            cache_name=f"{city}_{state}_boundary",
            overwrite=overwrite,
        )
        bbox = next(
            (
                result.get("boundingbox")
                for result in results
                if isinstance(result, dict)
                and isinstance(result.get("boundingbox"), list)
                and len(result["boundingbox"]) == 4
            ),
            None,
        )
        if bbox is None:
            raise DownloadError(f"Nominatim returned no bounding box for {city}, {state}")
        try:
            south, north, west, east = (float(value) for value in bbox)
        except (TypeError, ValueError) as exc:
            raise DownloadError(f"Nominatim returned an invalid bounding box for {city}, {state}") from exc

        service_url = self.TIGERWEB_BASE_URL.format(year=year)
        metadata = self._request_json(f"{service_url}?f=json")
        layers = metadata.get("layers", []) if isinstance(metadata, dict) else []
        tract_layers = [
            layer
            for layer in layers
            if isinstance(layer, dict)
            and str(layer.get("name", "")).strip().casefold() == "census tracts"
        ]
        if not tract_layers:
            raise DownloadError(
                f"TIGERweb ACS {year} service has no Census Tracts layer"
            )
        layer_id = tract_layers[0].get("id")
        if layer_id is None:
            raise DownloadError("TIGERweb Census Tracts layer has no id")

        features: list[object] = []
        offset = 0
        while True:
            query = urlencode(
                {
                    "where": "1=1",
                    "geometry": f"{west},{south},{east},{north}",
                    "geometryType": "esriGeometryEnvelope",
                    "inSR": "4326",
                    "spatialRel": "esriSpatialRelIntersects",
                    "outFields": "GEOID,STATE,COUNTY,TRACT,NAME",
                    "returnGeometry": "true",
                    "outSR": "4326",
                    "resultOffset": offset,
                    "resultRecordCount": 2000,
                    "f": "geojson",
                }
            )
            page = self._request_json(f"{service_url}/{layer_id}/query?{query}")
            page_features = page.get("features", []) if isinstance(page, dict) else []
            if not isinstance(page_features, list):
                raise DownloadError("TIGERweb returned malformed tract GeoJSON")
            features.extend(page_features)
            if len(page_features) < 2000:
                break
            offset += len(page_features)

        if not features:
            raise DownloadError(f"TIGERweb returned no tracts near {city}, {state}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        payload = {
            "type": "FeatureCollection",
            "source": "US Census Bureau TIGERweb",
            "acs_year": year,
            "features": features,
        }
        try:
            partial.write_text(json.dumps(payload), encoding="utf-8")
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return destination

    def download_lodes(
        self,
        *,
        state: str = "VA",
        year: int | None = None,
        segment: str = "S000",
        job_type: str = "JT00",
        include_auxiliary_od: bool = True,
        overwrite: bool = False,
    ) -> dict[str, Path]:
        """Download LODES home/work blocks, job counts, and commuting flows.

        The Origin-Destination file relates residence blocks to workplace
        blocks. RAC and WAC provide residence/workplace characteristics, and
        the crosswalk maps blocks to larger Census geographies.
        """

        state = self._normalize_state(state).lower()
        segment = segment.strip().upper()
        job_type = job_type.strip().upper()
        if not re.fullmatch(r"S\d{3}", segment):
            raise ValueError("segment must look like S000")
        if not re.fullmatch(r"JT\d{2}", job_type):
            raise ValueError("job_type must look like JT00")
        if year is not None and not 2002 <= year <= 2100:
            raise ValueError("year must be between 2002 and 2100")

        year = year or self._latest_lodes_year(
            state,
            segment=segment,
            job_type=job_type,
        )

        root_url = f"{self.LODES_BASE_URL}/{state}"
        output_dir = self.web_data_dir / "lodes" / str(year) / state.upper()
        filenames = {
            "od_main": f"{state}_od_main_{job_type}_{year}.csv.gz",
            "rac": f"{state}_rac_{segment}_{job_type}_{year}.csv.gz",
            "wac": f"{state}_wac_{segment}_{job_type}_{year}.csv.gz",
            "crosswalk": f"{state}_xwalk.csv.gz",
        }
        urls = {
            "od_main": f"{root_url}/od/{filenames['od_main']}",
            "rac": f"{root_url}/rac/{filenames['rac']}",
            "wac": f"{root_url}/wac/{filenames['wac']}",
            "crosswalk": f"{root_url}/{filenames['crosswalk']}",
        }
        if include_auxiliary_od:
            filenames["od_aux"] = f"{state}_od_aux_{job_type}_{year}.csv.gz"
            urls["od_aux"] = f"{root_url}/od/{filenames['od_aux']}"

        return {
            name: self._download(
                urls[name], output_dir / filename, overwrite=overwrite
            )
            for name, filename in filenames.items()
        }

    def download_ccd_school_directory(
        self,
        *,
        state_fips: str = "51",
        year: int = 2021,
        overwrite: bool = False,
    ) -> Path:
        """Download all paginated NCES CCD public-school directory records."""

        self._validate_state_fips(state_fips)
        if not 1986 <= year <= 2100:
            raise ValueError("year must be between 1986 and 2100")
        query = urlencode({"fips": state_fips})
        destination = (
            self.web_data_dir
            / "schools"
            / str(year)
            / f"ccd_school_directory_{year}_state_{state_fips}.json"
        )
        return self._download_paginated_json(
            f"{self.CCD_DIRECTORY_URL.format(year=year)}?{query}",
            destination,
            overwrite=overwrite,
        )

    def download_cdc_places_tracts(
        self,
        *,
        state: str = "VA",
        release: int = 2025,
        overwrite: bool = False,
    ) -> Path:
        """Download tract-level CDC PLACES depression and insurance controls.

        The 2025 GIS-friendly release includes ``depression_crudeprev`` and
        ``access2_crudeprev`` (lack of insurance among adults aged 18-64), as
        well as the other PLACES small-area health estimates.
        """

        state = self._normalize_state(state)
        if release != 2025:
            raise ValueError(
                "Only the CDC PLACES 2025 release is configured; pass release=2025"
            )
        query = urlencode(
            {
                "$where": f"stateabbr='{state}'",
                "$limit": 100000,
            }
        )
        destination = (
            self.web_data_dir
            / "health"
            / f"cdc_places_tract_{release}_{state}.csv"
        )
        return self._download(
            f"{self.CDC_PLACES_TRACT_URL}?{query}",
            destination,
            overwrite=overwrite,
        )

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
            destination = self.web_data_dir / "osm" / f"{safe_name}_residential_buildings.osm.json"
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
            self.web_data_dir / "osm" / f"{safe_name}_residential_buildings.osm.json",
            overwrite=overwrite,
        )

    def download_osm_activity_locations(
        self,
        *,
        city: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download candidate school and workplace locations from OSM.

        School/college features can be joined to CCD records. Office, retail,
        craft, commercial, and industrial features are candidate buildings to
        receive synthetic ``work_id`` values after LODES block allocation.
        """

        if not city.strip():
            raise ValueError("city must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{city}_{state}")
        destination = self.web_data_dir / "osm" / f"{safe_name}_activity_locations.osm.json"
        if self._is_cached(destination, overwrite):
            return destination
        area_filter = self._resolve_osm_boundary_filter(
            city, state, overwrite=overwrite
        )
        query = (
            "[out:json][timeout:180];("
            f'nwr["amenity"~"^(school|college|university|kindergarten)$"]{area_filter};'
            f'nwr["office"]{area_filter};'
            f'nwr["shop"]{area_filter};'
            f'nwr["craft"]{area_filter};'
            f'nwr["building"~"^(office|commercial|retail|industrial)$"]{area_filter};'
            ");out center tags;"
        )
        url = f"{self.OVERPASS_URL}?{urlencode({'data': query})}"
        return self._download(url, destination, overwrite=overwrite)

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
        include_pums: bool = True,
        include_lodes: bool = True,
        lodes_year: int | None = None,
        include_schools: bool = True,
        school_year: int | None = None,
        include_places: bool = True,
        places_release: int = 2025,
        include_osm_activity: bool | None = None,
        overwrite: bool = False,
    ) -> dict[str, object]:
        """Download all raw inputs for ``city`` and ``state``.

        OSM buildings are automatically limited to the city's administrative
        boundary. ACS/PUMS, LODES, CCD, and PLACES add the household, role,
        commute, school, depression, and insurance inputs used by later stages.
        All web downloads are stored under ``data/web``. That directory is
        cleared before each run, while other contents of ``data`` are retained.
        """

        state = self._normalize_state(state)
        if include_osm_activity is None:
            include_osm_activity = include_osm
        self._validate_hps_week_number(hps_week_number)
        state_fips = state_fips or self.STATE_FIPS.get(state)
        if state_fips is None:
            raise ValueError(f"No Census FIPS code is known for state {state!r}")

        self._clear_web_data()

        def download_with_timing(
            name: str,
            download: Callable[[], object],
        ) -> object:
            print(f"Downloading {name}...", flush=True)
            started_at = time.perf_counter()
            result = download()
            elapsed = time.perf_counter() - started_at
            print(f"Finished {name} in {elapsed:.2f} seconds.", flush=True)
            return result

        results: dict[str, object] = {
            "nps": download_with_timing(
                "NPS survey", lambda: self.download_nps_survey(overwrite=overwrite)
            ),
            "acs": download_with_timing(
                "ACS tract groups",
                lambda: self.download_acs_tract_groups(
                    state_fips=state_fips,
                    year=year,
                    overwrite=overwrite,
                ),
            ),
            "census_tract_geometries": download_with_timing(
                "Census tract geometries",
                lambda: self.download_census_tract_geometries(
                    city=city,
                    state=state,
                    year=year,
                    overwrite=overwrite,
                ),
            ),
            "cdc_county_vaccination": download_with_timing(
                "CDC county vaccination data",
                lambda: self.download_cdc_county_vaccination(
                    state=state,
                    date=vaccination_date,
                    overwrite=overwrite,
                ),
            ),
        }
        if include_hps:
            results[f"hps_week_{hps_week_number}"] = download_with_timing(
                "Household Pulse Survey",
                lambda: self.download_hps_week(
                    hps_week_number,
                    overwrite=overwrite,
                ),
            )
        if include_osm:
            results["osm_residential_buildings"] = download_with_timing(
                "OSM residential buildings",
                lambda: self.download_osm_residential_buildings(
                    city=city,
                    state=state,
                    overwrite=overwrite,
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
        if include_schools:
            results["ccd_school_directory"] = download_with_timing(
                "CCD school directory",
                lambda: self.download_ccd_school_directory(
                    state_fips=state_fips,
                    year=school_year or year,
                    overwrite=overwrite,
                ),
            )
        if include_places:
            results["cdc_places_tracts"] = download_with_timing(
                "CDC PLACES tract data",
                lambda: self.download_cdc_places_tracts(
                    state=state,
                    release=places_release,
                    overwrite=overwrite,
                ),
            )
        if include_osm_activity:
            results["osm_activity_locations"] = download_with_timing(
                "OSM activity locations",
                lambda: self.download_osm_activity_locations(
                    city=city,
                    state=state,
                    overwrite=overwrite,
                ),
            )
        return results

    def _clear_web_data(self) -> None:
        """Remove prior web downloads without touching other data artifacts."""

        shutil.rmtree(self.web_data_dir, ignore_errors=True)
        self.web_data_dir.mkdir(parents=True, exist_ok=True)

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
            raise

    def _request_json(self, url: str) -> object:
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                request = Request(url, headers={"User-Agent": self.user_agent})
                with urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except (HTTPError, URLError, OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(min(2 ** (attempt - 1), 4))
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
