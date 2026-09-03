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

    DEFAULT_ACS_GROUPS = (
        "B01001",  # sex by age
        "B03002",  # race and Hispanic origin
        "B15003",  # educational attainment
        "B19001",  # household income
        "B27001",  # health insurance by sex and age
        "B25001",  # total housing units
        "B25024",  # units in structure
    )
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

    def download_acs_tract_groups(
        self,
        *,
        state_fips: str = "51",
        year: int = 2021,
        groups: Iterable[str] = DEFAULT_ACS_GROUPS,
        county_fipses: Iterable[str] | None = None,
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

        counties = self._normalize_county_fipses(county_fipses)
        output_dir = self.web_data_dir / "acs" / str(year) / f"state_{state_fips}"
        results: dict[str, Path] = {}
        for group in normalized_groups:
            if not group.isalnum():
                raise ValueError(f"Invalid ACS group name: {group!r}")
            destination = output_dir / f"acs5_{year}_{state_fips}_{group}.json"
            results[group] = self._download_acs_tract_group(
                state_fips=state_fips,
                year=year,
                group=group,
                variables=self.ACS_GROUP_VARIABLES.get(group),
                county_fipses=counties,
                destination=destination,
                overwrite=overwrite,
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
        """Download ACS five-year person microdata for role and insurance synthesis.

        The default fields retain the PUMS household serial/person number,
        employment and school status, occupation, commute, and insurance
        variables needed to derive role and health coverage.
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
        county: str,
        state: str,
        year: int = 2021,
        overwrite: bool = False,
    ) -> Path:
        """Download Census tract GeoJSON intersecting a county's bounding box.

        The exact county polygon is retained in the companion Nominatim cache.
        Population generation performs the final polygon intersection locally,
        so the downloaded tract set may safely include nearby tracts.
        """

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        if year < 2005:
            raise ValueError("year must be an ACS five-year release year")
        safe_name = self._safe_name(f"{county}_{state}")
        destination = (
            self.web_data_dir
            / "geography"
            / str(year)
            / f"{safe_name}_tracts.geojson"
        )
        if self._is_cached(destination, overwrite):
            return destination

        results = self._query_nominatim(
            f"{county}, {state}, United States",
            cache_name=f"{county}_{state}_boundary",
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
            raise DownloadError(f"Nominatim returned no bounding box for {county}, {state}")
        try:
            south, north, west, east = (float(value) for value in bbox)
        except (TypeError, ValueError) as exc:
            raise DownloadError(f"Nominatim returned an invalid bounding box for {county}, {state}") from exc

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
            raise DownloadError(f"TIGERweb returned no tracts near {county}, {state}")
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
        county: str | None = None,
        state: str | None = None,
        south: float | None = None,
        west: float | None = None,
        north: float | None = None,
        east: float | None = None,
        area_name: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Download residential OSM buildings inside a county's OSM boundary.

        ``county`` and ``state`` are the preferred inputs. The legacy bounding
        box arguments remain supported for callers that already have a box,
        but a box is an approximation and does not follow the county boundary.
        """

        manifest: Path | None = None
        if county is not None or state is not None:
            if not county or not state:
                raise ValueError("county and state must be provided together")
            state = self._normalize_state(state)
            safe_name = self._safe_name(f"{county}_{state}")
            destination = self.web_data_dir / "osm" / f"{safe_name}_residential_buildings.osm.json"
            manifest = destination.with_suffix(destination.suffix + ".metadata.json")
            if self._residential_buildings_cached(destination, manifest, overwrite):
                return destination
            area_filter = self._resolve_osm_boundary_filter(
                county, state, overwrite=overwrite
            )
        else:
            if None in (south, west, north, east, area_name):
                raise ValueError("provide county and state, or a complete legacy bounding box")
            if not (-90 <= south < north <= 90):
                raise ValueError("latitude bounds must satisfy -90 <= south < north <= 90")
            if not (-180 <= west < east <= 180):
                raise ValueError("longitude bounds must satisfy -180 <= west < east <= 180")
            safe_name = self._safe_name(area_name)
            area_filter = f"({south},{west},{north},{east})"

        if not safe_name:
            raise ValueError("area_name must contain at least one letter or number")

        # Request the complete building inventory.  Residential classification
        # happens locally because many real homes are tagged only
        # ``building=yes`` and would be silently omitted by a narrow query.
        query = (
            "[out:json][timeout:180];("
            f'way["building"]{area_filter};'
            f'relation["building"]{area_filter};'
            f'node["addr:housenumber"]{area_filter};'
            ");out body;>;out skel qt;"
        )
        url = f"{self.OVERPASS_URL}?{urlencode({'data': query})}"
        path = self._download(
            url,
            self.web_data_dir / "osm" / f"{safe_name}_residential_buildings.osm.json",
            # A prior narrow-query cache has the same filename. Replace it
            # only after this broader inventory downloads successfully.
            overwrite=True,
        )
        if manifest is not None:
            manifest.write_text(
                json.dumps({"version": self.RESIDENTIAL_BUILDING_INVENTORY_VERSION}),
                encoding="utf-8",
            )
        return path

    def download_overture_housing_locations(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> dict[str, Path]:
        """Download county-bounded Overture building and address geometry.

        Overture streams only the requested bounding box from its public,
        cloud-hosted GeoParquet catalogue. It is a nationwide geometry source,
        not a census of verified residential units; ACS housing controls remain
        the authority for unit totals.
        """
        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        root = self.web_data_dir / "overture"
        paths = {
            "buildings": root / f"{safe_name}_buildings.geojson",
            "addresses": root / f"{safe_name}_addresses.geojson",
        }
        manifest = root / f"{safe_name}_housing.metadata.json"
        if self._overture_housing_cached(paths, manifest, overwrite):
            return paths

        results = self._query_nominatim(
            f"{county}, {state}, United States",
            cache_name=f"{county}_{state}_boundary",
            overwrite=overwrite,
        )
        bounds = self._bounding_box_from_results(results)
        if bounds is None:
            raise DownloadError(
                f"Nominatim returned no usable bounding box for {county}, {state}"
            )
        south, west, north, east = bounds
        bbox = f"{west},{south},{east},{north}"
        for feature_type, destination in (
            ("building", paths["buildings"]),
            ("address", paths["addresses"]),
        ):
            # The Overture CLI writes a single large GeoJSON export without a
            # byte total.  Publish an explicit indeterminate stage instead of
            # leaving the preceding coarse download percentage on screen.
            report_status(f"Downloading Overture {feature_type} inventory")
            self._download_overture_type(
                feature_type=feature_type,
                bbox=bbox,
                destination=destination,
            )
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(
                {
                    "version": self.OVERTURE_HOUSING_INVENTORY_VERSION,
                    "county": county,
                    "state": state,
                    "bbox": [west, south, east, north],
                    "provider": "Overture Maps public API",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return paths

    def _download_overture_type(
        self, *, feature_type: str, bbox: str, destination: Path
    ) -> None:
        executables = [path for path in (shutil.which("overturemaps"),) if path]
        if os.name == "nt":
            located = subprocess.run(
                ["where", "overturemaps"], text=True, capture_output=True, check=False
            )
            executables.extend(
                line.strip() for line in located.stdout.splitlines() if line.strip()
            )
            python_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python"
            if python_root.is_dir():
                executables.extend(
                    str(path)
                    for path in python_root.glob("Python*/Scripts/overturemaps.exe")
                    if path.is_file()
                )
        executables = list(dict.fromkeys(executables))
        if not executables:
            raise DownloadError(
                "Overture support requires the 'overturemaps' package. Install "
                "the project requirements and retry."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        errors: list[str] = []
        for executable in executables:
            command = [
                executable, "download", "--bbox", bbox, "--type", feature_type,
                "-f", "geojson", "--output", str(partial),
            ]
            try:
                completed = subprocess.run(
                    command, text=True, capture_output=True,
                    timeout=max(300.0, self.timeout * 5), check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append(str(exc))
                continue
            if completed.returncode == 0 and partial.is_file() and partial.stat().st_size > 0:
                partial.replace(destination)
                return
            errors.append((completed.stderr or completed.stdout).strip()[-500:])
            partial.unlink(missing_ok=True)
        raise DownloadError(
            f"Overture {feature_type} download failed: " + " | ".join(errors)
        )

    def download_osm_road_edges(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download every OSM ``highway`` edge intersecting a county bounding box.

        The output is a directed CSV suitable for constructing a road graph.
        Two directed rows are emitted for ordinary two-way roads; OSM one-way
        and roundabout tags emit only their legal direction. The bounding box
        intentionally preserves useful ingress and egress links for routing.
        """

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "osm" / f"{safe_name}_road_edges.csv"
        if self._is_cached(destination, overwrite):
            return destination

        results = self._query_nominatim(
            f"{county}, {state}, United States",
            cache_name=f"{county}_{state}_boundary",
            overwrite=overwrite,
        )
        bounds = self._bounding_box_from_results(results)
        if bounds is None:
            raise DownloadError(f"Nominatim returned no usable bounding box for {county}, {state}")
        south, west, north, east = bounds
        payload = self._request_overpass_json(
            "[out:json][timeout:900];"
            f'way["highway"]({south},{west},{north},{east});'
            "out body;>;out skel qt;"
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
            raise DownloadError("Overpass returned an unexpected road-edge payload")

        nodes: dict[int, tuple[float, float]] = {}
        ways: list[dict[str, object]] = []
        for element in payload["elements"]:
            if not isinstance(element, dict):
                continue
            if element.get("type") == "node":
                try:
                    node_id = int(element["id"])
                    latitude, longitude = float(element["lat"]), float(element["lon"])
                except (KeyError, TypeError, ValueError):
                    continue
                if -90 <= latitude <= 90 and -180 <= longitude <= 180:
                    nodes[node_id] = (latitude, longitude)
            elif element.get("type") == "way" and isinstance(element.get("nodes"), list):
                ways.append(element)

        fields = (
            "edge_id", "osm_way_id", "from_node_id", "to_node_id",
            "from_latitude", "from_longitude", "to_latitude", "to_longitude",
            "length_meters", "highway", "name", "oneway", "maxspeed",
            "lanes", "surface", "access", "motor_vehicle",
        )
        rows: list[dict[str, object]] = []
        for way in ways:
            try:
                way_id = int(way["id"])
                way_nodes = [int(node_id) for node_id in way["nodes"]]
            except (KeyError, TypeError, ValueError):
                continue
            tags = way.get("tags") if isinstance(way.get("tags"), dict) else {}
            if len(way_nodes) < 2 or not str(tags.get("highway", "")).strip():
                continue
            oneway = str(tags.get("oneway", "")).strip().casefold()
            if not oneway and str(tags.get("junction", "")).strip().casefold() == "roundabout":
                oneway = "yes"
            for position, (first_id, second_id) in enumerate(zip(way_nodes, way_nodes[1:])):
                first, second = nodes.get(first_id), nodes.get(second_id)
                if first is None or second is None or not self._edge_intersects_bounds(first, second, bounds):
                    continue
                directions = ((second_id, first_id, second, first, "reverse"),) if oneway == "-1" else ((first_id, second_id, first, second, "forward"),)
                if oneway not in {"yes", "true", "1", "-1"}:
                    directions = (*directions, (second_id, first_id, second, first, "reverse"))
                for from_id, to_id, source, target, direction in directions:
                    rows.append({
                        "edge_id": f"OSM:way/{way_id}:{position}:{direction}",
                        "osm_way_id": way_id,
                        "from_node_id": from_id,
                        "to_node_id": to_id,
                        "from_latitude": f"{source[0]:.8f}",
                        "from_longitude": f"{source[1]:.8f}",
                        "to_latitude": f"{target[0]:.8f}",
                        "to_longitude": f"{target[1]:.8f}",
                        "length_meters": f"{self._haversine_km(source, target) * 1000:.3f}",
                        "highway": tags.get("highway", ""), "name": tags.get("name", ""),
                        "oneway": oneway or "no", "maxspeed": tags.get("maxspeed", ""),
                        "lanes": tags.get("lanes", ""), "surface": tags.get("surface", ""),
                        "access": tags.get("access", ""), "motor_vehicle": tags.get("motor_vehicle", ""),
                    })
        if not rows:
            raise DownloadError(f"Overpass returned no usable highway edges for {county}, {state}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            with partial.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        print(f"Road edges: {len(rows):,} directed OSM highway segments in the {county}, {state} bounding box.")
        return destination

    def download_osm_activity_locations(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download candidate school, workplace, and daily-activity locations from OSM.

        Office, retail, craft, commercial, and industrial features are
        candidate buildings to
        receive synthetic ``work_id`` values after LODES block allocation.
        """

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "osm" / f"{safe_name}_activity_locations.osm.json"
        if self._is_cached(destination, overwrite):
            return destination
        area_filter = self._resolve_osm_boundary_filter(
            county, state, overwrite=overwrite
        )
        # A single all-activity query routinely exceeds Overpass's response
        # timeout for counties such as Cook. Requesting activity classes
        # separately keeps each response bounded and lets us retry a mirror.
        filters = (
            ("schools", ('nwr["amenity"~"^(school|college|university|kindergarten)$"]',)),
            ("restaurants", ('nwr["amenity"~"^(restaurant|cafe|fast_food|food_court)$"]',)),
            ("errand amenities", ('nwr["amenity"~"^(pharmacy|bank|post_office|marketplace|clinic|doctors)$"]',)),
            ("errand retail", ('nwr["shop"~"^(supermarket|convenience|department_store|mall|clothes|shoes|hardware|furniture|electronics|beauty|hairdresser|bakery|butcher|greengrocer|variety_store|general|discount)$"]',)),
            ("recreation", ('nwr["leisure"~"^(park|garden|pitch|sports_centre|fitness_centre|stadium|playground|swimming_pool)$"]',)),
            # Keep sparse rural counties from depending on one combined
            # workplace query: an Overpass timeout for either tag used to
            # discard the otherwise bounded activity download.
            ("office workplaces", ('nwr["office"]',)),
            ("craft workplaces", ('nwr["craft"]',)),
        )
        elements: dict[tuple[str, object], object] = {}
        for index, (label, activity_filters) in enumerate(filters):
            handled = report_progress("Downloading OSM locations", index, len(filters))
            if not handled:
                print(f"Downloading OSM {label}...", flush=True)
            clauses = "".join(f"{activity_filter}{area_filter};" for activity_filter in activity_filters)
            query = f"[out:json][timeout:300];({clauses});out center tags;"
            payload = self._request_overpass_json(query)
            if not isinstance(payload, dict):
                raise DownloadError("Overpass returned an unexpected activity-location payload")
            for element in payload.get("elements", []):
                if isinstance(element, dict) and "type" in element and "id" in element:
                    elements[(str(element["type"]), element["id"])] = element
        report_progress("Downloading OSM locations", len(filters), len(filters))
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            partial.write_text(json.dumps({"elements": list(elements.values())}), encoding="utf-8")
            if partial.stat().st_size == 0:
                raise DownloadError("Overpass returned no activity-location response")
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return destination

    def download_osm_parking_locations(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download non-garage OSM parking locations in a county to CSV.

        The result includes OSM nodes, ways, and relations tagged
        ``amenity=parking``.  Garage-specific values, multi-storey and
        underground parking, and ``building=parking`` structures are excluded;
        these are not suitable mobile-clinic staging locations.
        """

        return self._download_osm_locations_csv(
            county=county,
            state=state,
            filename_suffix="parking_locations",
            query_filters=(
                'nwr["amenity"="parking"]["parking"!="garage"]["parking"!="garage_boxes"]["parking"!="multi-storey"]["parking"!="underground"]["building"!="parking"]',
            ),
            overwrite=overwrite,
        )

    def download_osm_healthcare_locations(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download and merge general-public OSM and HRSA healthcare to one CSV.

        OSM supplies pharmacies, clinics, doctors' offices, hospitals, nurses,
        and community health workers.  HRSA supplies active Health Center
        Program service-delivery and look-alike sites, which fills important
        safety-net gaps when a clinic has not been mapped in OSM. HRSA
        school-based clinics are omitted because their access is restricted to
        enrolled students and they should not suppress community van demand.
        The returned file is the existing ``*_healthcare_locations.csv``
        interface used by both optimizers and visualizations.
        """

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "osm" / f"{safe_name}_healthcare_locations.csv"
        # Refresh older merged files once so school-based sites are removed
        # from the derived county inventory.
        if (
            self._is_cached(destination, overwrite)
            and self._csv_has_column(destination, "source")
            and self._csv_has_column(destination, "healthcare_inventory_version")
        ):
            return destination

        osm_path = self._download_osm_locations_csv(
            county=county,
            state=state,
            filename_suffix="healthcare_locations_osm",
            query_filters=(
                'nwr["amenity"~"^(clinic|doctors|hospital|pharmacy)$"]',
                'nwr["healthcare"~"^(clinic|doctor|hospital|pharmacy|nurse|community_health_worker)$"]',
            ),
            overwrite=overwrite,
        )
        hrsa_path = self._download(
            self.HRSA_HEALTH_CENTER_SITES_URL,
            self.web_data_dir / "hrsa" / "health_center_service_delivery_and_lookalike_sites.csv",
            overwrite=overwrite,
        )
        osm_rows = self._read_csv_rows(osm_path)
        hrsa_rows = self._hrsa_healthcare_rows(hrsa_path, county=county, state=state)
        merged = self._merge_healthcare_rows(osm_rows, hrsa_rows)
        fieldnames = (
            "source_id", "source", "osm_type", "osm_id", "name", "latitude", "longitude",
            "amenity", "healthcare", "parking", "address", "operator", "healthcare_inventory_version",
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            with partial.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(merged)
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        print(
            f"Healthcare locations: {len(osm_rows):,} from OSM + "
            f"{len(hrsa_rows):,} from HRSA = {len(merged):,} after deduplication."
        )
        return destination

    def download_hrsa_mua_polygons(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download current designated HRSA MUA/P polygons intersecting a county.

        The returned GeoJSON is queried against the county's Nominatim boundary,
        rather than matching the service-area name.  This includes designations
        whose names differ from the county name but whose geometry serves county
        residents.  A valid empty FeatureCollection is written when HRSA reports
        no currently designated MUA/P polygons for the county.
        """

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "hrsa" / f"{safe_name}_mua.geojson"
        if self._hrsa_mua_cache_is_valid(destination, overwrite):
            return destination

        boundary_results = self._query_nominatim(
            f"{county}, {state}, United States",
            cache_name=f"{county}_{state}_boundary",
            overwrite=overwrite,
        )
        county_geometry = next(
            (
                result.get("geojson")
                for result in boundary_results
                if isinstance(result, dict)
                and isinstance(result.get("geojson"), dict)
                and str(result["geojson"].get("type", "")) in {"Polygon", "MultiPolygon"}
            ),
            None,
        )
        esri_geometry = self._geojson_to_esri_polygon(county_geometry)
        if esri_geometry is None:
            raise DownloadError(f"Nominatim returned no usable county polygon for {county}, {state}")

        geometry_query = {
            "geometry": json.dumps(esri_geometry, separators=(",", ":")),
            "geometryType": "esriGeometryPolygon",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "geojson",
        }
        source = "HRSA MUA/P perimeter polygons"
        source_url = self.HRSA_MUA_PERIMETER_URL
        source_is_fallback = False
        source_snapshot_date: str | None = None
        try:
            primary_query = {
                **geometry_query,
                "where": (
                    f"STATE_FIPS_CODE='{self.STATE_FIPS[state]}' "
                    "AND STATUS_DESCRIPTION='Designated'"
                ),
                "outFields": (
                    "SOURCE_ID,SERVICE_AREA_NAME,DESIGNATION_TYPE_DESCRIPTION,"
                    "STATUS_DESCRIPTION,DESIGNATION_DT,UPDATE_DT"
                ),
            }
            response = self._request_json(self.HRSA_MUA_PERIMETER_URL, form=primary_query)
            features = self._arcgis_geojson_features(response, source="HRSA")
        except DownloadError as exc:
            print(f"HRSA MUA/P query failed ({exc}); using the ArcGIS snapshot fallback.")
            fallback_query = {
                **geometry_query,
                "where": (
                    f"PriStFips='{self.STATE_FIPS[state]}' "
                    "AND MuaStatD='Designated'"
                ),
                "outFields": (
                    "MuaSrcID,MuaSvcArNM,MuaDgnTypD,MuaStatD,MuaDgnDT,MuaUpdDt"
                ),
            }
            response = self._request_json(self.HRSA_MUA_FALLBACK_URL, form=fallback_query)
            fallback_features = self._arcgis_geojson_features(
                response, source="ArcGIS MUA/P snapshot fallback"
            )
            features = [self._normalize_mua_fallback_feature(feature) for feature in fallback_features]
            source = "ArcGIS Online mirror of HRSA MUA/P snapshot"
            source_url = self.HRSA_MUA_FALLBACK_URL
            source_is_fallback = True
            source_snapshot_date = self.HRSA_MUA_FALLBACK_SNAPSHOT_DATE

        payload = {
            "type": "FeatureCollection",
            "source": source,
            "source_url": source_url,
            "source_is_fallback": source_is_fallback,
            "source_snapshot_date": source_snapshot_date,
            "cache_version": self.HRSA_MUA_CACHE_VERSION,
            "query_succeeded": True,
            "county": county,
            "state": state,
            "features": features,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            partial.write_text(json.dumps(payload), encoding="utf-8")
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return destination

    def _hrsa_mua_cache_is_valid(self, destination: Path, overwrite: bool) -> bool:
        """Accept old populated caches and only explicitly confirmed empty caches."""

        if not self._is_cached(destination, overwrite):
            return False
        try:
            payload = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
            return False
        features = payload.get("features")
        if not isinstance(features, list):
            return False
        # Previous code converted ArcGIS {"error": ...} responses into empty
        # FeatureCollections.  Do not trust an old empty cache unless a newer
        # downloader explicitly recorded that the query succeeded.
        return bool(features) or payload.get("query_succeeded") is True

    @staticmethod
    def _arcgis_geojson_features(payload: object, *, source: str) -> list[object]:
        """Validate an ArcGIS GeoJSON response without hiding service errors."""

        if not isinstance(payload, dict):
            raise DownloadError(f"{source} returned a non-object MUA/P response")
        error = payload.get("error")
        if isinstance(error, dict):
            code = error.get("code", "unknown")
            message = error.get("message", "unknown ArcGIS error")
            raise DownloadError(f"{source} ArcGIS error {code}: {message}")
        features = payload.get("features")
        if payload.get("type") != "FeatureCollection" or not isinstance(features, list):
            raise DownloadError(f"{source} returned malformed MUA/P GeoJSON")
        return features

    @staticmethod
    def _normalize_mua_fallback_feature(feature: object) -> object:
        """Translate the snapshot mirror's abbreviated fields to HRSA names."""

        if not isinstance(feature, dict):
            raise DownloadError("ArcGIS MUA/P snapshot returned a malformed feature")
        properties = feature.get("properties")
        if not isinstance(properties, dict):
            raise DownloadError("ArcGIS MUA/P snapshot feature has no properties")
        normalized = {
            "SOURCE_ID": properties.get("MuaSrcID"),
            "SERVICE_AREA_NAME": properties.get("MuaSvcArNM"),
            "DESIGNATION_TYPE_DESCRIPTION": properties.get("MuaDgnTypD"),
            "STATUS_DESCRIPTION": properties.get("MuaStatD"),
            "DESIGNATION_DT": properties.get("MuaDgnDT"),
            "UPDATE_DT": properties.get("MuaUpdDt"),
        }
        return {**feature, "properties": normalized}

    @staticmethod
    def _csv_has_column(path: Path, column: str) -> bool:
        """Return whether a cached CSV has a named column."""

        try:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                return column in (csv.DictReader(handle).fieldnames or ())
        except OSError:
            return False

    @staticmethod
    def _read_csv_rows(path: Path) -> list[dict[str, str]]:
        """Read a UTF-8 CSV while replacing missing values with empty strings."""

        with path.open(newline="", encoding="utf-8-sig") as handle:
            return [
                {key: value or "" for key, value in row.items() if key is not None}
                for row in csv.DictReader(handle)
            ]

    @staticmethod
    def _normalized_county_name(value: str) -> str:
        value = value.casefold().replace("city of ", "")
        value = re.sub(
            r"\b(county|parish|borough|municipality|census area|city)\b", "", value,
        )
        return re.sub(r"[^a-z0-9]+", "", value)

    @staticmethod
    def _normalized_location_name(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", value.casefold())

    @staticmethod
    def _is_school_based_site(site_name: str) -> bool:
        """Identify HRSA school-based sites that are not general community access."""

        normalized = site_name.casefold()
        return any(marker in normalized for marker in (
            "school", "school-based", "school based", "schoolbase", "sbhc",
        ))

    def _hrsa_healthcare_rows(
        self,
        path: Path,
        *,
        county: str,
        state: str,
    ) -> list[dict[str, str]]:
        """Normalize active HRSA health-center sites for one county."""

        wanted_county = self._normalized_county_name(county)
        rows: list[dict[str, str]] = []
        for row in self._read_csv_rows(path):
            if row.get("Site State Abbreviation", "").strip().upper() != state:
                continue
            if self._normalized_county_name(row.get("Complete County Name", "")) != wanted_county:
                continue
            if row.get("Site Status Description", "").strip().casefold() != "active":
                continue
            site_name = row.get("Site Name", "").strip()
            if self._is_school_based_site(site_name):
                continue
            try:
                longitude = float(row.get("Geocoding Artifact Address Primary X Coordinate", ""))
                latitude = float(row.get("Geocoding Artifact Address Primary Y Coordinate", ""))
            except ValueError:
                continue
            if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
                continue
            location_id = row.get("Health Center Location Identification Number", "").strip()
            health_center_id = (
                row.get("Health Center Number", "").strip()
                or row.get("BPHC Assigned Number", "").strip()
            )
            # HRSA location IDs are coarse codes reused by numerous sites in a
            # health center (and can be values such as "1").  Build a stable
            # location-level key from the identifying site fields instead.
            if not location_id or not health_center_id:
                continue
            address = ", ".join(
                value for value in (
                    row.get("Site Address", "").strip(),
                    row.get("Site City", "").strip(),
                    state,
                    row.get("Site Postal Code", "").strip(),
                ) if value
            )
            source_key = "|".join((
                health_center_id,
                row.get("BPHC Assigned Number", "").strip(),
                location_id,
                site_name.casefold(),
                f"{latitude:.8f}",
                f"{longitude:.8f}",
            ))
            source_id = f"HRSA:{health_center_id}:{hashlib.sha1(source_key.encode('utf-8')).hexdigest()[:16]}"
            rows.append({
                "source_id": source_id, "source": "HRSA",
                "osm_type": "", "osm_id": "",
                "name": site_name,
                "latitude": f"{latitude:.8f}", "longitude": f"{longitude:.8f}",
                "amenity": "clinic", "healthcare": "health_center", "parking": "",
                "address": address,
                "operator": row.get("Health Center Name", "").strip(),
                "healthcare_inventory_version": self.HEALTHCARE_INVENTORY_VERSION,
            })
        return rows

    @staticmethod
    def _locations_within_km(first: Mapping[str, str], second: Mapping[str, str], radius_km: float = 0.15) -> bool:
        """Return whether two normalized healthcare rows are geographically colocated."""

        latitude_a, longitude_a = math.radians(float(first["latitude"])), math.radians(float(first["longitude"]))
        latitude_b, longitude_b = math.radians(float(second["latitude"])), math.radians(float(second["longitude"]))
        value = math.sin((latitude_b - latitude_a) / 2) ** 2
        value += math.cos(latitude_a) * math.cos(latitude_b) * math.sin((longitude_b - longitude_a) / 2) ** 2
        return 2 * 6371.0088 * math.asin(math.sqrt(value)) <= radius_km

    def _merge_healthcare_rows(
        self,
        osm_rows: list[dict[str, str]],
        hrsa_rows: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Merge sources, retaining OSM for an already-mapped colocated facility."""

        merged: list[dict[str, str]] = []
        for row in osm_rows:
            normalized = dict(row)
            normalized["source"] = "OSM"
            normalized["healthcare_inventory_version"] = self.HEALTHCARE_INVENTORY_VERSION
            merged.append(normalized)
        for hrsa_row in hrsa_rows:
            hrsa_name = self._normalized_location_name(hrsa_row["name"])
            duplicate = any(
                hrsa_name
                and hrsa_name == self._normalized_location_name(existing.get("name", ""))
                and self._locations_within_km(hrsa_row, existing)
                for existing in merged
            )
            if not duplicate:
                merged.append(hrsa_row)
        return sorted(merged, key=lambda row: row["source_id"])

    def _download_osm_locations_csv(
        self,
        *,
        county: str,
        state: str,
        filename_suffix: str,
        query_filters: tuple[str, ...],
        overwrite: bool,
    ) -> Path:
        """Download tagged OSM locations inside a county and normalize to CSV."""

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "osm" / f"{safe_name}_{filename_suffix}.csv"
        if self._is_cached(destination, overwrite):
            return destination

        area_filter = self._resolve_osm_boundary_filter(
            county, state, overwrite=overwrite
        )
        clauses = "".join(f"{query_filter}{area_filter};" for query_filter in query_filters)
        payload = self._request_overpass_json(
            f"[out:json][timeout:300];({clauses});out center tags;"
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
            raise DownloadError("Overpass returned an unexpected location payload")

        fieldnames = (
            "source_id", "osm_type", "osm_id", "name", "latitude", "longitude",
            "amenity", "healthcare", "parking", "address", "operator",
        )
        rows: list[dict[str, object]] = []
        seen: set[tuple[str, object]] = set()
        for element in payload["elements"]:
            if not isinstance(element, dict):
                continue
            osm_type, osm_id = element.get("type"), element.get("id")
            if not isinstance(osm_type, str) or osm_id is None:
                continue
            key = (osm_type, osm_id)
            if key in seen:
                continue
            seen.add(key)
            latitude, longitude = self._osm_location_coordinates(element)
            if latitude is None or longitude is None:
                continue
            tags = element.get("tags") if isinstance(element.get("tags"), dict) else {}
            rows.append({
                "source_id": f"OSM:{osm_type}/{osm_id}",
                "osm_type": osm_type,
                "osm_id": osm_id,
                "name": tags.get("name", ""),
                "latitude": latitude,
                "longitude": longitude,
                "amenity": tags.get("amenity", ""),
                "healthcare": tags.get("healthcare", ""),
                "parking": tags.get("parking", ""),
                "address": self._osm_address(tags),
                "operator": tags.get("operator", ""),
            })

        rows.sort(key=lambda row: (str(row["osm_type"]), str(row["osm_id"])))
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            with partial.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return destination

    @staticmethod
    def _osm_location_coordinates(element: dict[str, object]) -> tuple[float | None, float | None]:
        """Return a node's coordinates or the center supplied for an OSM area."""

        coordinates = element.get("center")
        if not isinstance(coordinates, dict):
            coordinates = element
        latitude, longitude = coordinates.get("lat"), coordinates.get("lon")
        if isinstance(latitude, (int, float)) and isinstance(longitude, (int, float)):
            return float(latitude), float(longitude)
        return None, None

    @staticmethod
    def _osm_address(tags: dict[object, object]) -> str:
        """Format the address tags commonly present in OSM location records."""

        parts = [
            str(tags[key]).strip()
            for key in ("addr:housenumber", "addr:street", "addr:city", "addr:state", "addr:postcode")
            if str(tags.get(key, "")).strip()
        ]
        return ", ".join(parts)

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
        cleared before each run, while other contents of ``data`` are retained.
        """

        state = self._normalize_state(state)
        state_fips = state_fips or self.STATE_FIPS.get(state)
        if state_fips is None:
            raise ValueError(f"No Census FIPS code is known for state {state!r}")

        self._clear_web_data()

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

    def _clear_web_data(self) -> None:
        """Remove prior web downloads without touching other data artifacts."""

        shutil.rmtree(self.web_data_dir, ignore_errors=True)
        self.web_data_dir.mkdir(parents=True, exist_ok=True)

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
                if attempt < self.retries:
                    # The primary public Overpass instance explicitly asks
                    # clients that receive HTTP 429 to wait 30 seconds.  A
                    # short exponential retry immediately repeats a rejected
                    # query, consumes all retries, and can extend the block.
                    delay = min(2 ** (attempt - 1), 4)
                    if isinstance(exc, HTTPError) and exc.code == 429:
                        delay = self.OVERPASS_RATE_LIMIT_COOLDOWN_SECONDS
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
    """Run the API-backed POI download/inventory function from a batch file."""
    parser = argparse.ArgumentParser(description="Download city POIs and build a Vaxim optimizer candidate inventory.")
    parser.add_argument("--vaccination-pois", action="store_true")
    parser.add_argument("--city", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--base-inventory", required=True)
    parser.add_argument("--population")
    parser.add_argument("--coverage-target", type=float, default=0.7)
    parser.add_argument("--output", required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--permanent-capacity", type=float, default=75.0)
    parser.add_argument("--temporary-capacity", type=float, default=150.0)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if not args.vaccination_pois:
        parser.error("Use --vaccination-pois to run the city POI download.")
    paths = DatasetDownloader(args.data_dir).download_vaccination_poi_candidates(
        city=args.city, state=args.state, permanent_capacity_per_day=args.permanent_capacity,
        temporary_capacity_per_day=args.temporary_capacity, overwrite=args.refresh,
        base_inventory_path=args.base_inventory, optimizer_inventory_path=args.output,
        population_path=args.population, coverage_target=args.coverage_target,
    )
    print(f"Candidate POIs: {paths['poi_csv']}")
    print(f"Optimizer inventory: {paths['optimizer_inventory']}")


if __name__ == "__main__":
    main()
