"""Download the raw public datasets used by Vaxim population generation."""

from __future__ import annotations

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
    VA_VACCINATION_URL = (
        "https://raw.githubusercontent.com/evonhoene/"
        "Population-Generation-for-Public-Health-ABMs/"
        "main/Census_Tract_VA_Vaccine_Data.xlsx"
    )
    HPS_WEEK_41_URLS = (
        "https://www2.census.gov/programs-surveys/demo/datasets/"
        "hhp/2022/wk41/HPS_Week41_PUF_CSV.zip",
        "https://www2.census.gov/programs-surveys/demo/datasets/"
        "hhp/2021/wk41/HPS_Week41_PUF_CSV.zip",
    )
    ACS_BASE_URL = "https://api.census.gov/data/{year}/acs/acs5"
    CDC_COUNTY_URL = "https://data.cdc.gov/resource/8xkx-amqh.csv"
    OVERPASS_URL = "https://overpass-api.de/api/interpreter"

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

    def download_va_vaccination_validation(
        self, *, overwrite: bool = False
    ) -> Path:
        """Download Virginia census-tract vaccination validation data."""

        return self._download(
            self.VA_VACCINATION_URL,
            self.data_dir / "validation" / "Census_Tract_VA_Vaccine_Data.xlsx",
            overwrite=overwrite,
        )

    def download_hps_week_41(self, *, overwrite: bool = False) -> Path:
        """Download the Census Household Pulse Survey Week 41 CSV archive."""

        destination = self.data_dir / "surveys" / "HPS_Week41_PUF_CSV.zip"
        if self._is_cached(destination, overwrite):
            return destination

        errors: list[str] = []
        for url in self.HPS_WEEK_41_URLS:
            try:
                return self._download(url, destination, overwrite=True)
            except DownloadError as exc:
                errors.append(str(exc))
        raise DownloadError(
            "Household Pulse Survey Week 41 was unavailable from all known "
            f"Census URLs: {'; '.join(errors)}"
        )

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
        south: float,
        west: float,
        north: float,
        east: float,
        area_name: str,
        overwrite: bool = False,
    ) -> Path:
        """Download residential OSM buildings inside a bounding box.

        This optional input supports a later household-to-building allocation
        stage; the population-generation script itself does not require it.
        Large regions should use a bulk OSM extract instead of Overpass.
        """

        if not (-90 <= south < north <= 90):
            raise ValueError("latitude bounds must satisfy -90 <= south < north <= 90")
        if not (-180 <= west < east <= 180):
            raise ValueError("longitude bounds must satisfy -180 <= west < east <= 180")
        safe_name = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in area_name.strip()
        ).strip("_")
        if not safe_name:
            raise ValueError("area_name must contain at least one letter or number")

        bbox = f"{south},{west},{north},{east}"
        building_types = "house|residential|apartments|detached|semidetached_house|terrace"
        query = (
            "[out:json][timeout:180];("
            f'way["building"~"^({building_types})$"]({bbox});'
            f'relation["building"~"^({building_types})$"]({bbox});'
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
        state_fips: str = "51",
        state: str = "VA",
        year: int = 2021,
        vaccination_date: str = "2021-12-30",
        include_hps: bool = True,
        osm_bbox: tuple[float, float, float, float] | None = None,
        osm_area_name: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, object]:
        """Download all raw inputs discussed for population generation."""

        results: dict[str, object] = {
            "nps": self.download_nps_survey(overwrite=overwrite),
            "va_validation": self.download_va_vaccination_validation(
                overwrite=overwrite
            ),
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
            results["hps_week_41"] = self.download_hps_week_41(
                overwrite=overwrite
            )
        if osm_bbox is not None:
            if osm_area_name is None:
                raise ValueError("osm_area_name is required when osm_bbox is provided")
            results["osm_residential_buildings"] = (
                self.download_osm_residential_buildings(
                    south=osm_bbox[0],
                    west=osm_bbox[1],
                    north=osm_bbox[2],
                    east=osm_bbox[3],
                    area_name=osm_area_name,
                    overwrite=overwrite,
                )
            )
        return results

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
