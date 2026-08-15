"""Generate tract-aware synthetic adult populations from Vaxim datasets.

The implementation follows Von Hoene et al. (2025): individual public-health
survey records are fitted to spatially aggregated ACS constraints with
iterative proportional fitting (IPF), integerised with truncate-replicate-
sample (TRS), and expanded into one CSV row per synthetic person.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import os
import posixpath
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZipFile

from .data_downloader import DatasetDownloader


class PopulationGenerationError(RuntimeError):
    """Raised when the available inputs cannot produce a population."""


@dataclass(frozen=True)
class _SurveyDonor:
    source_id: object
    profile: tuple[str, str, str, str, str]
    raw: Mapping[str, object]


class SyntheticPopulationGenerator:
    """Create a county-representative synthetic population for a US city.

    ``city`` identifies the containing county. ACS census-tract distributions
    for that entire county are used so an optional smaller population remains
    spatially and demographically representative of the county. The donor
    survey and all population counts are for adults aged 18 and over.
    """

    CENSUS_API_URL = "https://api.census.gov/data/{year}/acs/acs5"
    NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

    DIMENSIONS = ("sex", "race_ethnicity", "age_group", "education", "income")
    CATEGORIES = {
        "sex": ("male", "female"),
        "race_ethnicity": (
            "white_non_hispanic",
            "black_non_hispanic",
            "hispanic",
            "other",
        ),
        "age_group": ("18-29", "30-49", "50-64", "65+"),
        "education": ("no_bachelors", "bachelors_or_higher"),
        "income": ("under_50000", "50000_99999", "100000_plus"),
    }
    REQUIRED_ACS_GROUPS = ("B01001", "B03002", "B15003", "B19001")
    SURVEY_RECODE_COLUMNS = {
        "ID",
        "male",
        "female",
        "EduTriHSBSorHigher",
        "race1",
        "Income2",
        "Age_Gallup",
        "vaccine",
    }
    OUTPUT_COLUMNS = (
        "agent_id",
        "city",
        "state",
        "county",
        "tract_geoid",
        "source_survey_id",
        "sex",
        "race_ethnicity",
        "age_group",
        "education",
        "household_income",
        "vaccinated",
    )

    def __init__(
        self,
        data_dir: str | Path = "data",
        *,
        year: int = 2021,
        seed: int = 123,
        max_iterations: int = 250,
        tolerance: float = 1e-6,
        timeout: float = 60.0,
        retries: int = 3,
        user_agent: str = "Vaxim-SyntheticPopulationGenerator/1.0",
    ) -> None:
        if year < 2005:
            raise ValueError("year must be an ACS five-year release year")
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if tolerance <= 0:
            raise ValueError("tolerance must be positive")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if retries < 1:
            raise ValueError("retries must be at least 1")

        self.data_dir = Path(data_dir)
        self.year = year
        self.seed = seed
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.timeout = timeout
        self.retries = retries
        self.user_agent = user_agent
        self.last_diagnostics: dict[str, object] = {}

    def generate(
        self,
        city: str,
        state: str,
        population: int | None = None,
        *,
        output_path: str | Path | None = None,
    ) -> Path:
        """Generate a CSV and return its path.

        When ``population`` is omitted, the Census ACS API supplies the city's
        adult (18+) population. In both cases, county tract marginals determine
        the representative demographic and spatial distribution.
        """

        city = city.strip()
        if not city:
            raise ValueError("city must not be empty")
        state = self._normalize_state(state)
        if population is not None and (isinstance(population, bool) or population < 1):
            raise ValueError("population must be a positive integer")
        if population is not None and int(population) != population:
            raise ValueError("population must be a positive integer")

        acs_tables = self._load_acs_tables(state)
        county_hint = self._resolve_county(city, state)
        county, county_fips = self._match_county(
            county_hint, acs_tables["B01001"].values()
        )
        tracts = self._build_tract_constraints(
            acs_tables, state_fips=DatasetDownloader.STATE_FIPS[state], county_fips=county_fips
        )
        if not tracts:
            raise PopulationGenerationError(
                f"No usable adult census tracts were found for {county}, {state}"
            )

        if population is None:
            population = self._fetch_city_adult_population(city, state)
            population_source = f"{self.year} ACS five-year place estimate"
        else:
            population = int(population)
            population_source = "caller supplied"

        donors, survey_columns = self._load_survey_donors()
        tract_sizes = self._largest_remainder(
            population,
            [(tract["geoid"], float(tract["adult_population"])) for tract in tracts],
        )

        if output_path is None:
            safe_city = self._safe_name(city)
            output_path = self.data_dir / f"{safe_city}_{state}_synthetic_population.csv"
        destination = Path(output_path)
        if destination.suffix.casefold() != ".csv":
            raise ValueError("output_path must end in .csv")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")

        survey_output_columns = [
            column for column in survey_columns if column not in self.SURVEY_RECODE_COLUMNS
        ]
        fieldnames = list(self.OUTPUT_COLUMNS) + [
            f"survey_{column}" for column in survey_output_columns
        ]
        rng = random.Random(self.seed)
        agent_id = 0
        nonconverged: list[str] = []

        try:
            with partial.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                for tract in sorted(tracts, key=lambda item: str(item["geoid"])):
                    tract_population = tract_sizes[str(tract["geoid"])]
                    if tract_population == 0:
                        continue
                    targets = self._scale_constraints(tract["constraints"], tract_population)
                    weights, converged = self._fit_ipf(donors, targets)
                    if not converged:
                        nonconverged.append(str(tract["geoid"]))
                    replication_counts = self._integerise_trs(
                        weights, tract_population, rng
                    )
                    for donor, count in zip(donors, replication_counts):
                        for _ in range(count):
                            agent_id += 1
                            row = {
                                "agent_id": agent_id,
                                "city": city,
                                "state": state,
                                "county": county,
                                "tract_geoid": tract["geoid"],
                                "source_survey_id": donor.source_id,
                                "sex": donor.profile[0],
                                "race_ethnicity": donor.profile[1],
                                "age_group": donor.profile[2],
                                "education": donor.profile[3],
                                "household_income": donor.profile[4],
                                "vaccinated": self._as_int(donor.raw.get("vaccine")),
                            }
                            row.update(
                                {
                                    f"survey_{column}": donor.raw.get(column, "")
                                    for column in survey_output_columns
                                }
                            )
                            writer.writerow(row)

            if agent_id != population:
                raise PopulationGenerationError(
                    f"Generated {agent_id} rows, expected exactly {population}"
                )
            os.replace(partial, destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise

        self.last_diagnostics = {
            "population": population,
            "population_source": population_source,
            "adult_population": True,
            "city": city,
            "state": state,
            "county": county,
            "county_fips": county_fips,
            "tracts_with_agents": sum(size > 0 for size in tract_sizes.values()),
            "survey_donors": len(donors),
            "nonconverged_tracts": nonconverged,
            "output_path": str(destination),
        }
        return destination

    def _load_acs_tables(self, state: str) -> dict[str, dict[str, dict[str, object]]]:
        state_fips = DatasetDownloader.STATE_FIPS.get(state)
        if state_fips is None:
            raise ValueError(f"No Census FIPS code is known for state {state!r}")
        root = self.data_dir / "acs" / str(self.year) / f"state_{state_fips}"
        tables: dict[str, dict[str, dict[str, object]]] = {}
        missing: list[Path] = []
        for group in self.REQUIRED_ACS_GROUPS:
            path = root / f"acs5_{self.year}_{state_fips}_{group}.json"
            if not path.is_file():
                missing.append(path)
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list) or len(payload) < 2:
                raise PopulationGenerationError(f"Malformed ACS dataset: {path}")
            header = payload[0]
            rows: dict[str, dict[str, object]] = {}
            for values in payload[1:]:
                row = dict(zip(header, values))
                geoid = f"{row.get('state', '')}{row.get('county', '')}{row.get('tract', '')}"
                if len(geoid) == 11:
                    rows[geoid] = row
            tables[group] = rows
        if missing:
            formatted = ", ".join(str(path) for path in missing)
            raise PopulationGenerationError(
                "Required ACS files are missing. Run DatasetDownloader."
                f"download_acs_tract_groups first. Missing: {formatted}"
            )
        return tables

    def _build_tract_constraints(
        self,
        tables: Mapping[str, Mapping[str, Mapping[str, object]]],
        *,
        state_fips: str,
        county_fips: str,
    ) -> list[dict[str, object]]:
        prefix = f"{state_fips}{county_fips}"
        common_geoids = set.intersection(
            *(set(table) for table in tables.values())
        )
        tracts: list[dict[str, object]] = []
        for geoid in sorted(value for value in common_geoids if value.startswith(prefix)):
            age = tables["B01001"][geoid]
            race = tables["B03002"][geoid]
            education = tables["B15003"][geoid]
            income = tables["B19001"][geoid]

            male = self._sum_estimates(age, range(7, 26))
            female = self._sum_estimates(age, range(31, 50))
            adult_population = male + female
            if adult_population <= 0:
                continue

            white = self._estimate(race, "B03002_003E")
            black = self._estimate(race, "B03002_004E")
            hispanic = self._estimate(race, "B03002_012E")
            race_total = self._estimate(race, "B03002_001E")
            other = max(0.0, race_total - white - black - hispanic)

            bachelors = self._sum_estimates(education, range(22, 26))
            education_total = self._estimate(education, "B15003_001E")
            no_bachelors = max(0.0, education_total - bachelors)

            under_50000 = self._sum_estimates(income, range(2, 11))
            between_50000_99999 = self._sum_estimates(income, range(11, 14))
            at_least_100000 = self._sum_estimates(income, range(14, 18))

            constraints = {
                "sex": {"male": male, "female": female},
                "race_ethnicity": {
                    "white_non_hispanic": white,
                    "black_non_hispanic": black,
                    "hispanic": hispanic,
                    "other": other,
                },
                "age_group": {
                    "18-29": self._sum_estimates(age, range(7, 12))
                    + self._sum_estimates(age, range(31, 36)),
                    "30-49": self._sum_estimates(age, range(12, 16))
                    + self._sum_estimates(age, range(36, 40)),
                    "50-64": self._sum_estimates(age, range(16, 20))
                    + self._sum_estimates(age, range(40, 44)),
                    "65+": self._sum_estimates(age, range(20, 26))
                    + self._sum_estimates(age, range(44, 50)),
                },
                "education": {
                    "no_bachelors": no_bachelors,
                    "bachelors_or_higher": bachelors,
                },
                "income": {
                    "under_50000": under_50000,
                    "50000_99999": between_50000_99999,
                    "100000_plus": at_least_100000,
                },
            }
            if all(sum(values.values()) > 0 for values in constraints.values()):
                tracts.append(
                    {
                        "geoid": geoid,
                        "adult_population": adult_population,
                        "constraints": constraints,
                    }
                )
        return tracts

    def _load_survey_donors(self) -> tuple[list[_SurveyDonor], list[str]]:
        path = self.data_dir / "surveys" / "NPS_Dataset.xlsx"
        if not path.is_file():
            raise PopulationGenerationError(
                f"Survey dataset is missing: {path}. Run "
                "DatasetDownloader.download_nps_survey first."
            )
        records, columns = self._read_xlsx_records(path, "Survey Data")
        donors: list[_SurveyDonor] = []
        for record in records:
            try:
                profile = self._recode_profile(record)
            except (KeyError, ValueError) as exc:
                source_id = record.get("ID", "unknown")
                raise PopulationGenerationError(
                    f"Cannot recode NPS survey record {source_id}: {exc}"
                ) from exc
            donors.append(
                _SurveyDonor(
                    source_id=record.get("ID", ""),
                    profile=profile,
                    raw=record,
                )
            )
        if not donors:
            raise PopulationGenerationError("The NPS survey contains no usable records")
        return donors, columns

    def _fit_ipf(
        self,
        donors: Sequence[_SurveyDonor],
        targets: Mapping[str, Mapping[str, float]],
    ) -> tuple[list[float], bool]:
        cell_counts: dict[tuple[str, ...], int] = defaultdict(int)
        for donor in donors:
            cell_counts[donor.profile] += 1
        target_total = sum(targets["sex"].values())
        cell_weights = {
            profile: target_total / len(donors) for profile in cell_counts
        }

        converged = False
        for _ in range(self.max_iterations):
            for dimension_index, dimension in enumerate(self.DIMENSIONS):
                current = {category: 0.0 for category in self.CATEGORIES[dimension]}
                for profile, count in cell_counts.items():
                    current[profile[dimension_index]] += cell_weights[profile] * count
                factors: dict[str, float] = {}
                for category, target in targets[dimension].items():
                    if current[category] <= 0:
                        raise PopulationGenerationError(
                            f"Survey has no support for {dimension}={category}"
                        )
                    factors[category] = target / current[category]
                for profile in cell_weights:
                    cell_weights[profile] *= factors[profile[dimension_index]]

            if self._ipf_error(cell_counts, cell_weights, targets) <= self.tolerance:
                converged = True
                break

        return [cell_weights[donor.profile] for donor in donors], converged

    def _ipf_error(
        self,
        cell_counts: Mapping[tuple[str, ...], int],
        cell_weights: Mapping[tuple[str, ...], float],
        targets: Mapping[str, Mapping[str, float]],
    ) -> float:
        maximum = 0.0
        for dimension_index, dimension in enumerate(self.DIMENSIONS):
            current = {category: 0.0 for category in self.CATEGORIES[dimension]}
            for profile, count in cell_counts.items():
                current[profile[dimension_index]] += cell_weights[profile] * count
            for category, target in targets[dimension].items():
                error = abs(current[category] - target) / max(1.0, target)
                maximum = max(maximum, error)
        return maximum

    @staticmethod
    def _integerise_trs(
        weights: Sequence[float], target_population: int, rng: random.Random
    ) -> list[int]:
        integers = [math.floor(max(0.0, weight)) for weight in weights]
        deficit = target_population - sum(integers)
        if deficit < 0:
            raise PopulationGenerationError("IPF weights exceed the target population")
        if deficit == 0:
            return integers

        remainders = [max(0.0, weight - integer) for weight, integer in zip(weights, integers)]
        eligible = [index for index, remainder in enumerate(remainders) if remainder > 0]
        if deficit > len(eligible):
            raise PopulationGenerationError(
                "TRS integerisation has too few positive fractional weights"
            )
        if deficit == len(eligible):
            selected = eligible
        else:
            selected = heapq.nsmallest(
                deficit,
                eligible,
                key=lambda index: -math.log(max(rng.random(), 1e-300))
                / remainders[index],
            )
        for index in selected:
            integers[index] += 1
        return integers

    def _scale_constraints(
        self,
        constraints: Mapping[str, Mapping[str, float]],
        population: int,
    ) -> dict[str, dict[str, float]]:
        scaled: dict[str, dict[str, float]] = {}
        for dimension, categories in constraints.items():
            # The source framework replaces zero ACS marginals with a small
            # positive value so IPF does not create irreversible zero weights.
            positive = {category: max(0.0001, value) for category, value in categories.items()}
            total = sum(positive.values())
            scaled[dimension] = {
                category: population * value / total
                for category, value in positive.items()
            }
        return scaled

    def _resolve_county(self, city: str, state: str) -> str:
        cache_path = (
            self.data_dir / "osm" / f"{self._safe_name(f'{city}_{state}')}_boundary.json"
        )
        if cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            query = urlencode(
                {
                    "q": f"{city}, {state}, United States",
                    "format": "jsonv2",
                    "limit": 5,
                    "countrycodes": "us",
                    "addressdetails": 1,
                }
            )
            payload = self._request_json(f"{self.NOMINATIM_URL}?{query}")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if not isinstance(payload, list):
            raise PopulationGenerationError("Unexpected Nominatim response")
        for result in payload:
            address = result.get("address", {}) if isinstance(result, dict) else {}
            county = address.get("county") if isinstance(address, dict) else None
            if isinstance(county, str) and county.strip():
                return county.strip()
        raise PopulationGenerationError(f"Could not resolve a county for {city}, {state}")

    @staticmethod
    def _match_county(
        county_hint: str, age_rows: Iterable[Mapping[str, object]]
    ) -> tuple[str, str]:
        counties: dict[str, str] = {}
        for row in age_rows:
            name = str(row.get("NAME", ""))
            parts = [part.strip() for part in name.split(",")]
            if len(parts) >= 3 and row.get("county"):
                counties[parts[-2]] = str(row["county"])

        def key(value: str) -> str:
            value = value.casefold().strip()
            if value.startswith("city of "):
                value = f"{value[8:]} city"
            return re.sub(r"[^a-z0-9]+", "", value)

        exact = [(name, fips) for name, fips in counties.items() if key(name) == key(county_hint)]
        if len(exact) == 1:
            return exact[0]

        def core(value: str) -> str:
            value = value.casefold().replace("city of ", "")
            return re.sub(
                r"[^a-z0-9]+",
                "",
                re.sub(
                    r"\b(county|parish|borough|municipality|census area|city)\b",
                    "",
                    value,
                ),
            )

        fallback = [
            (name, fips) for name, fips in counties.items() if core(name) == core(county_hint)
        ]
        if len(fallback) == 1:
            return fallback[0]
        raise PopulationGenerationError(
            f"County {county_hint!r} could not be matched unambiguously to the ACS files"
        )

    def _fetch_city_adult_population(self, city: str, state: str) -> int:
        state_fips = DatasetDownloader.STATE_FIPS[state]
        census_api_key = os.getenv("CENSUS_API_KEY")
        if not census_api_key:
            raise PopulationGenerationError(
                "CENSUS_API_KEY must be set when population is omitted"
            )
        child_variables = [
            *(f"B01001_{number:03d}E" for number in range(3, 7)),
            *(f"B01001_{number:03d}E" for number in range(27, 31)),
        ]
        variables = ["NAME", "B01001_001E", *child_variables]
        query = urlencode(
            {
                "get": ",".join(variables),
                "for": "place:*",
                "in": f"state:{state_fips}",
                "key": census_api_key,
            }
        )
        payload = self._request_json(
            f"{self.CENSUS_API_URL.format(year=self.year)}?{query}"
        )
        if not isinstance(payload, list) or len(payload) < 2:
            raise PopulationGenerationError("Unexpected Census ACS place response")
        rows = [dict(zip(payload[0], values)) for values in payload[1:]]

        def place_key(value: str) -> str:
            label = value.split(",", 1)[0].casefold().strip()
            label = re.sub(
                r"\s+(city|town|village|borough|cdp|municipality|balance)$", "", label
            )
            return re.sub(r"[^a-z0-9]+", "", label)

        matches = [row for row in rows if place_key(str(row.get("NAME", ""))) == place_key(city)]
        if len(matches) != 1:
            names = [str(row.get("NAME", "")) for row in matches]
            raise PopulationGenerationError(
                f"Could not uniquely match {city}, {state} in the Census place API: {names}"
            )
        row = matches[0]
        total = self._as_int(row["B01001_001E"])
        children = sum(self._as_int(row[variable]) for variable in child_variables)
        adults = total - children
        if adults < 1:
            raise PopulationGenerationError(
                f"Census returned no adult population for {city}, {state}"
            )
        return adults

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
        raise PopulationGenerationError(
            f"Failed to retrieve required geographic data after {self.retries} attempts: "
            f"{last_error}"
        ) from last_error

    @staticmethod
    def _recode_profile(record: Mapping[str, object]) -> tuple[str, str, str, str, str]:
        male = str(record["male"])
        if male.startswith("1-"):
            sex = "male"
        elif male.startswith("0-"):
            sex = "female"
        else:
            raise ValueError(f"unknown sex category {record['male']!r}")

        race_value = str(record["race1"]).casefold()
        if race_value.startswith("white"):
            race = "white_non_hispanic"
        elif race_value.startswith("black"):
            race = "black_non_hispanic"
        elif race_value.startswith("hispanic"):
            race = "hispanic"
        elif race_value.startswith("other"):
            race = "other"
        else:
            raise ValueError(f"unknown race category {record['race1']!r}")

        age_value = str(record["Age_Gallup"]).casefold()
        if age_value.startswith("18-29"):
            age = "18-29"
        elif age_value.startswith("30-49"):
            age = "30-49"
        elif age_value.startswith("50-64"):
            age = "50-64"
        elif age_value.startswith("65"):
            age = "65+"
        else:
            raise ValueError(f"unknown age category {record['Age_Gallup']!r}")

        education_value = str(record["EduTriHSBSorHigher"]).casefold()
        if education_value.startswith("bachelor"):
            education = "bachelors_or_higher"
        elif education_value.startswith(("high school", "some college")):
            education = "no_bachelors"
        else:
            raise ValueError(
                f"unknown education category {record['EduTriHSBSorHigher']!r}"
            )

        income_value = str(record["Income2"]).casefold()
        if "100,000" in income_value:
            income = "100000_plus"
        elif "50,000-99,999" in income_value:
            income = "50000_99999"
        elif "under" in income_value or "20,000-49,999" in income_value:
            income = "under_50000"
        else:
            raise ValueError(f"unknown income category {record['Income2']!r}")

        return sex, race, age, education, income

    @staticmethod
    def _largest_remainder(
        total: int, weighted_keys: Sequence[tuple[str, float]]
    ) -> dict[str, int]:
        weight_sum = sum(max(0.0, weight) for _, weight in weighted_keys)
        if weight_sum <= 0:
            raise PopulationGenerationError("Cannot allocate population across zero weights")
        exact = [total * max(0.0, weight) / weight_sum for _, weight in weighted_keys]
        allocation = [math.floor(value) for value in exact]
        deficit = total - sum(allocation)
        order = sorted(
            range(len(weighted_keys)),
            key=lambda index: (-(exact[index] - allocation[index]), weighted_keys[index][0]),
        )
        for index in order[:deficit]:
            allocation[index] += 1
        return {
            key: count for (key, _), count in zip(weighted_keys, allocation)
        }

    @staticmethod
    def _read_xlsx_records(path: Path, sheet_name: str) -> tuple[list[dict[str, object]], list[str]]:
        main_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
        rel_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
        package_rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
        q = lambda tag: f"{{{main_ns}}}{tag}"

        with ZipFile(path) as archive:
            workbook = ET.fromstring(archive.read("xl/workbook.xml"))
            relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            relationship_targets = {
                rel.attrib["Id"]: rel.attrib["Target"]
                for rel in relationships.findall(f"{{{package_rel_ns}}}Relationship")
            }
            target = None
            sheets = workbook.find(q("sheets"))
            for sheet in [] if sheets is None else sheets:
                if sheet.attrib.get("name") == sheet_name:
                    target = relationship_targets[sheet.attrib[f"{{{rel_ns}}}id"]]
                    break
            if target is None:
                raise PopulationGenerationError(
                    f"Worksheet {sheet_name!r} is missing from {path}"
                )
            sheet_path = target.lstrip("/")
            if not sheet_path.startswith("xl/"):
                sheet_path = posixpath.normpath(posixpath.join("xl", sheet_path))

            shared: list[str] = []
            if "xl/sharedStrings.xml" in archive.namelist():
                shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
                for item in shared_root.findall(q("si")):
                    shared.append("".join(node.text or "" for node in item.iter(q("t"))))

            root = ET.fromstring(archive.read(sheet_path))
            rows: list[list[object]] = []
            for row in root.iter(q("row")):
                values: dict[int, object] = {}
                for cell in row.findall(q("c")):
                    reference = cell.attrib.get("r", "A1")
                    match = re.match(r"([A-Z]+)", reference)
                    if not match:
                        continue
                    column_index = 0
                    for character in match.group(1):
                        column_index = column_index * 26 + ord(character) - ord("A") + 1
                    column_index -= 1
                    cell_type = cell.attrib.get("t")
                    value_node = cell.find(q("v"))
                    if cell_type == "inlineStr":
                        inline = cell.find(q("is"))
                        value: object = "" if inline is None else "".join(
                            node.text or "" for node in inline.iter(q("t"))
                        )
                    elif value_node is None:
                        value = ""
                    elif cell_type == "s":
                        value = shared[int(value_node.text or 0)]
                    elif cell_type == "b":
                        value = value_node.text == "1"
                    elif cell_type in {"str", "e"}:
                        value = value_node.text or ""
                    else:
                        numeric = value_node.text or ""
                        try:
                            number = float(numeric)
                            value = int(number) if number.is_integer() else number
                        except ValueError:
                            value = numeric
                    values[column_index] = value
                if values:
                    width = max(values) + 1
                    rows.append([values.get(index, "") for index in range(width)])

        if not rows:
            return [], []
        columns = [str(value) for value in rows[0]]
        records = [
            {column: row[index] if index < len(row) else "" for index, column in enumerate(columns)}
            for row in rows[1:]
        ]
        return records, columns

    @staticmethod
    def _estimate(row: Mapping[str, object], variable: str) -> float:
        try:
            value = float(row.get(variable, 0) or 0)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, value)

    @classmethod
    def _sum_estimates(cls, row: Mapping[str, object], numbers: Iterable[int]) -> float:
        group = next(
            (str(key).split("_")[0] for key in row if re.match(r"B\d{5}_\d{3}E$", str(key))),
            "",
        )
        return sum(cls._estimate(row, f"{group}_{number:03d}E") for number in numbers)

    @staticmethod
    def _as_int(value: object) -> int:
        return int(float(str(value)))

    @staticmethod
    def _normalize_state(state: str) -> str:
        normalized = state.strip().upper()
        if normalized not in DatasetDownloader.STATE_FIPS:
            raise ValueError("state must be a two-letter US postal abbreviation")
        return normalized

    @staticmethod
    def _safe_name(name: str) -> str:
        return "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in name.strip()
        ).strip("_")


def main(
    city: str,
    state: str,
    population: int | None = None,
    *,
    data_dir: str | Path = "data",
    seed: int = 123,
) -> Path:
    """Programmatic entry point for synthetic population generation."""

    generator = SyntheticPopulationGenerator(data_dir=data_dir, seed=seed)
    return generator.generate(city, state, population)


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a county-representative synthetic adult population with "
            "IPF and TRS integerisation."
        )
    )
    parser.add_argument("city", help="US city name")
    parser.add_argument("state", help="two-letter state abbreviation")
    parser.add_argument(
        "population",
        nargs="?",
        type=int,
        help="optional adult population; defaults to the ACS city estimate",
    )
    parser.add_argument("--data-dir", default="data", help="Vaxim data directory")
    parser.add_argument("--seed", type=int, default=123, help="TRS random seed")
    args = parser.parse_args()
    output = main(
        args.city,
        args.state,
        args.population,
        data_dir=args.data_dir,
        seed=args.seed,
    )
    print(output)


if __name__ == "__main__":
    _cli()
