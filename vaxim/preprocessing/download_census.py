"""CensusDownloads: internal implementation used by DatasetDownloader."""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
from typing import Iterable
from urllib.parse import urlencode
from .download_errors import DownloadError


class CensusDownloads:
    DEFAULT_ACS_GROUPS = (
        "B01001",  # sex by age
        "B03002",  # race and Hispanic origin
        "B15003",  # educational attainment
        "B19001",  # household income
        "B27001",  # health insurance by sex and age
        "B25001",  # total housing units
        "B25024",  # units in structure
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
