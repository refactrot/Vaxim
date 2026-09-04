"""Generate tract-aware synthetic adult populations from Vaxim datasets.

The implementation follows Von Hoene et al. (2025): individual public-health
survey records are fitted to spatially aggregated ACS constraints with
iterative proportional fitting (IPF), integerised with truncate-replicate-
sample (TRS), and expanded into one CSV row per synthetic person.
"""

from __future__ import annotations

import argparse
import csv
import gzip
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
from .population_types import PopulationGenerationError, _SurveyDonor, _PumsDonor, _ResidentialBuilding, _SyntheticAgent
from vaxim.progress import report_progress


from .population_demographics import PopulationDemographics
from .population_housing import PopulationHousing
from .population_workplaces import PopulationWorkplaces
from .population_geography import PopulationGeography

class SyntheticPopulationGenerator(PopulationDemographics, PopulationHousing, PopulationWorkplaces, PopulationGeography):
    """Create a boundary-constrained synthetic adult population for a US county.

    ACS controls are retained only for census tracts intersecting the county's
    administrative polygon. The donor survey and all population counts are for
    adults aged 18 and over.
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
    REQUIRED_ACS_GROUPS = (
        "B01001",
        "B03002",
        "B15003",
        "B19001",
        "B27001",
        "B25001",
        "B25024",
    )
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
        "state",
        "county",
        "tract_geoid",
        "source_survey_id",
        "source_pums_serial_number",
        "sex",
        "race_ethnicity",
        "age_group",
        "education",
        "household_income",
        "role",
        "household_id",
        "home_id",
        "home_source",
        "home_latitude",
        "home_longitude",
        "work_id",
        "work_assignment_source",
        "health_insured",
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
        self._last_home_assignment: dict[str, int] = {}

    def generate(
        self,
        county: str,
        state: str,
        population: int | None = None,
        *,
        output_path: str | Path | None = None,
    ) -> Path:
        """Generate a CSV and return its path.

        When ``population`` is omitted, summed Census ACS tract controls supply
        the county adult (18+) population. In both cases, county-tract marginals
        determine the demographic and spatial distribution.
        """

        county = county.strip()
        if not county:
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        if population is not None and (isinstance(population, bool) or population < 1):
            raise ValueError("population must be a positive integer")
        if population is not None and int(population) != population:
            raise ValueError("population must be a positive integer")

        print(f"Generating synthetic population for {county}, {state}...", flush=True)
        print("Loading ACS controls and county geography...", flush=True)
        acs_tables = self._load_acs_tables(state)
        county_name, county_fips = self._match_county(county, acs_tables["B01001"].values())
        county_boundary = self._load_county_boundary(county, state)
        tract_geometries = self._load_tract_geometries(county, state)
        selected_geoids = {
            geoid
            for geoid, geometry in tract_geometries.items()
            if geoid[2:5] == county_fips
            and self._geometries_overlap(county_boundary, geometry)
        }
        if not selected_geoids:
            raise PopulationGenerationError(
                f"No census tracts intersect the boundary of {county}, {state}"
            )
        county_fipses = [county_fips]
        county_names = {county_fips: county_name}
        county_tracts = self._build_tract_constraints(
            acs_tables,
            state_fips=DatasetDownloader.STATE_FIPS[state],
            county_fips=county_fips,
        )
        tracts = [
            tract for tract in county_tracts if str(tract["geoid"]) in selected_geoids
        ]
        if not tracts:
            raise PopulationGenerationError(
                f"No usable adult census tracts intersect the boundary of {county}, {state}"
            )

        if population is None:
            population = sum(int(tract["adult_population"]) for tract in tracts)
            population_source = f"{self.year} ACS five-year selected-tract estimate"
        else:
            population = int(population)
            population_source = "caller supplied"

        donors, survey_columns = self._load_survey_donors()
        print(
            f"Selected {len(tracts):,} census tracts and loaded {len(donors):,} survey donors.",
            flush=True,
        )
        tract_sizes = self._largest_remainder(
            population,
            [(tract["geoid"], float(tract["adult_population"])) for tract in tracts],
        )

        if output_path is None:
            safe_county = self._safe_name(county)
            output_path = self.data_dir / f"{safe_county}_{state}_synthetic_population.csv"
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
        agents_by_tract: dict[str, list[_SyntheticAgent]] = defaultdict(list)

        try:
            active_tracts = [
                tract
                for tract in sorted(tracts, key=lambda item: str(item["geoid"]))
                if tract_sizes[str(tract["geoid"])] > 0
            ]
            print("Fitting tract demographics and creating agents...", flush=True)
            tract_progress = self._show_progress(
                "  Tracts", 0, len(active_tracts), last=-1
            )
            for tract_index, tract in enumerate(active_tracts, start=1):
                geoid = str(tract["geoid"])
                tract_population = tract_sizes[geoid]
                targets = self._scale_constraints(tract["constraints"], tract_population)
                weights, converged = self._fit_ipf(donors, targets)
                if not converged:
                    nonconverged.append(geoid)
                replication_counts = self._integerise_trs(weights, tract_population, rng)
                for donor, count in zip(donors, replication_counts):
                    for _ in range(count):
                        agent_id += 1
                        agents_by_tract[geoid].append(
                            _SyntheticAgent(
                                agent_id,
                                geoid,
                                donor,
                                household_income=donor.profile[4],
                            )
                        )
                tract_progress = self._show_progress(
                    "  Tracts", tract_index, len(active_tracts), last=tract_progress
                )

            if agent_id != population:
                raise PopulationGenerationError(
                    f"Generated {agent_id} rows, expected exactly {population}"
                )

            print(
                "Enriching agents with homes, health, school, and work data...",
                flush=True,
            )
            enrichment_diagnostics = self._enrich_agents(
                agents_by_tract,
                tracts=tracts,
                county=county,
                state=state,
                county_fipses=set(county_fipses),
                tract_geometries={
                    geoid: tract_geometries[geoid]
                    for geoid in selected_geoids
                    if geoid in tract_geometries
                },
                rng=rng,
            )

            with partial.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=fieldnames)
                writer.writeheader()
                print("Writing CSV...", flush=True)
                rows_written = 0
                csv_progress = self._show_progress("  Rows", 0, population, last=-1)
                for geoid in sorted(agents_by_tract):
                    for agent in agents_by_tract[geoid]:
                        donor = agent.donor
                        row = {
                            "agent_id": agent.agent_id,
                            "state": state,
                            "county": county_names[geoid[2:5]],
                            "tract_geoid": geoid,
                            "source_survey_id": donor.source_id,
                            "source_pums_serial_number": agent.pums_serial_number,
                            "sex": donor.profile[0],
                            "race_ethnicity": donor.profile[1],
                            "age_group": donor.profile[2],
                            "education": donor.profile[3],
                            "household_income": agent.household_income,
                            "role": agent.role,
                            "household_id": agent.household_id,
                            "home_id": agent.home_id,
                            "home_source": agent.home_source,
                            "home_latitude": agent.home_latitude,
                            "home_longitude": agent.home_longitude,
                            "work_id": agent.work_id,
                            "work_assignment_source": agent.work_assignment_source,
                            "health_insured": agent.health_insured,
                            "vaccinated": agent.vaccinated,
                        }
                        row.update(
                            {
                                f"survey_{column}": donor.raw.get(column, "")
                                for column in survey_output_columns
                            }
                        )
                        writer.writerow(row)
                        rows_written += 1
                        csv_progress = self._show_progress(
                            "  Rows", rows_written, population, last=csv_progress
                        )
            os.replace(partial, destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise

        print(f"Finished. Wrote {population:,} agents to {destination}.", flush=True)

        self.last_diagnostics = {
            "population": population,
            "population_source": population_source,
            "adult_population": True,
            "requested_county": county,
            "state": state,
            "county": (
                county_names[county_fipses[0]]
                if len(county_fipses) == 1
                else None
            ),
            "county_fips": county_fipses[0] if len(county_fipses) == 1 else None,
            "counties": [county_names[fips] for fips in county_fipses],
            "county_fipses": county_fipses,
            "tract_selection_method": "positive_area_county_boundary_overlap",
            "county_tracts_considered": len(county_tracts),
            "county_tracts_selected": len(tracts),
            "tracts_with_agents": sum(size > 0 for size in tract_sizes.values()),
            "survey_donors": len(donors),
            "nonconverged_tracts": nonconverged,
            "output_path": str(destination),
            **enrichment_diagnostics,
        }
        return destination

    @staticmethod
    def _show_progress(label: str, completed: int, total: int, *, last: int) -> int:
        """Render an in-place progress bar and return the displayed percent."""

        percent = 100 if total == 0 else int(completed * 100 / total)
        if report_progress(label, completed, total):
            return percent
        if percent == last and completed < total:
            return last
        width = 30
        filled = width * percent // 100
        bar = "#" * filled + "-" * (width - filled)
        print(
            f"\r{label}: [{bar}] {percent:3d}% ({completed:,}/{total:,})",
            end="\n" if completed >= total else "",
            flush=True,
        )
        return percent

    def _load_acs_tables(self, state: str) -> dict[str, dict[str, dict[str, object]]]:
        state_fips = DatasetDownloader.STATE_FIPS.get(state)
        if state_fips is None:
            raise ValueError(f"No Census FIPS code is known for state {state!r}")
        root = self._existing_data_path(
            Path("acs") / str(self.year) / f"state_{state_fips}",
            kind="directory",
        )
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

    def _data_candidates(self, relative: str | Path) -> list[Path]:
        relative = Path(relative)
        return [self.data_dir / "web" / relative, self.data_dir / relative]

    def _existing_data_path(
        self, relative: str | Path, *, kind: str = "file"
    ) -> Path:
        candidates = self._data_candidates(relative)
        predicate = Path.is_dir if kind == "directory" else Path.is_file
        for candidate in candidates:
            if predicate(candidate):
                return candidate
        return candidates[0]

    def _glob_data(self, relative: str | Path, pattern: str) -> list[Path]:
        matches: list[Path] = []
        for root in self._data_candidates(relative):
            if root.is_dir():
                matches.extend(root.glob(pattern))
        return sorted(set(matches))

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
            insurance = tables["B27001"][geoid]
            housing = tables["B25001"][geoid]
            structure = tables["B25024"][geoid]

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
            insured_adults = self._sum_estimates(
                insurance,
                (10, 13, 16, 19, 22, 25, 28, 38, 41, 44, 47, 50, 53, 56),
            )
            uninsured_adults = self._sum_estimates(
                insurance,
                (11, 14, 17, 20, 23, 26, 29, 39, 42, 45, 48, 51, 54, 57),
            )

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
                        "insured_probability": insured_adults
                        / max(1.0, insured_adults + uninsured_adults),
                        "housing_units": max(1, round(self._estimate(housing, "B25001_001E"))),
                        "units_in_structure": {
                            str(number): self._estimate(structure, f"B25024_{number:03d}E")
                            for number in range(1, 12)
                        },
                    }
                )
        return tracts


    def _load_survey_donors(self) -> tuple[list[_SurveyDonor], list[str]]:
        path = self._existing_data_path(Path("surveys") / "NPS_Dataset.xlsx")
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
    def _safe_int(value: object, default: int = 0) -> int:
        try:
            return int(float(str(value)))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _safe_float(value: object, default: float = 0.0) -> float:
        try:
            return float(str(value))
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _age_group(age: int) -> str:
        if age < 30:
            return "18-29"
        if age < 50:
            return "30-49"
        if age < 65:
            return "50-64"
        return "65+"

    @staticmethod
    def _income_group(income: float) -> str:
        if income < 50_000:
            return "under_50000"
        if income < 100_000:
            return "50000_99999"
        return "100000_plus"

    @staticmethod
    def _probability_odds(probability: float) -> float:
        probability = min(0.999999, max(0.000001, probability))
        return probability / (1.0 - probability)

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
    county: str,
    state: str,
    population: int | None = None,
    *,
    data_dir: str | Path = "data",
    seed: int = 123,
    output_path: str | Path | None = None,
) -> Path:
    """Programmatic entry point for synthetic population generation."""

    generator = SyntheticPopulationGenerator(data_dir=data_dir, seed=seed)
    return generator.generate(county, state, population, output_path=output_path)


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate a county-boundary synthetic adult population with "
            "IPF and TRS integerisation."
        )
    )
    parser.add_argument("county", help="US county name")
    parser.add_argument("state", help="two-letter state abbreviation")
    parser.add_argument(
        "population",
        nargs="?",
        type=int,
        help="optional adult population; defaults to the ACS county estimate",
    )
    parser.add_argument("--data-dir", default="data", help="Vaxim data directory")
    parser.add_argument("--seed", type=int, default=123, help="TRS random seed")
    parser.add_argument("--output", help="Output population CSV path")
    args = parser.parse_args()
    output = main(
        args.county,
        args.state,
        args.population,
        data_dir=args.data_dir,
        seed=args.seed,
        output_path=args.output,
    )
    print(output)


if __name__ == "__main__":
    _cli()
