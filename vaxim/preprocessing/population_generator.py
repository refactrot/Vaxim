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
from vaxim.progress import report_progress


class PopulationGenerationError(RuntimeError):
    """Raised when the available inputs cannot produce a population."""


@dataclass(frozen=True)
class _SurveyDonor:
    source_id: object
    profile: tuple[str, str, str, str, str]
    raw: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _PumsDonor:
    serial_number: str
    sex: str
    age_group: str
    role: str
    is_worker: bool
    is_student: bool
    school_level: str
    health_insured: bool
    weight: float


@dataclass(frozen=True, slots=True)
class _ResidentialBuilding:
    home_id: str
    longitude: float
    latitude: float
    unit_capacity: int = 1
    source: str = "osm_residential_unit"


@dataclass(slots=True)
class _SyntheticAgent:
    agent_id: int
    tract_geoid: str
    donor: _SurveyDonor
    pums_serial_number: str = ""
    pums_health_insured: bool = False
    is_worker: bool = False
    is_student: bool = False
    school_level: str = ""
    role: str = ""
    household_income: str = ""
    household_id: str = ""
    home_id: str = ""
    home_source: str = ""
    home_latitude: float | None = None
    home_longitude: float | None = None
    work_id: str = ""
    work_assignment_source: str = ""
    health_insured: int = 0
    vaccinated: int = 0


class SyntheticPopulationGenerator:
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

    def _enrich_agents(
        self,
        agents_by_tract: Mapping[str, list[_SyntheticAgent]],
        *,
        tracts: Sequence[Mapping[str, object]],
        county: str,
        state: str,
        county_fipses: set[str],
        tract_geometries: Mapping[str, Mapping[str, object]],
        rng: random.Random,
    ) -> dict[str, object]:
        """Add home, activity, insurance, and health attributes."""

        print("  Loading PUMS donors...", flush=True)
        pums_buckets = self._load_pums_donors(state)
        tract_metadata = {str(tract["geoid"]): tract for tract in tracts}
        all_agents = [agent for agents in agents_by_tract.values() for agent in agents]

        demographic_buckets: dict[tuple[str, str], list[_SyntheticAgent]] = (
            defaultdict(list)
        )
        for agent in all_agents:
            demographic_buckets[
                (agent.donor.profile[0], agent.donor.profile[2])
            ].append(agent)
        print("  Matching agents to PUMS donors...", flush=True)
        donor_progress = self._show_progress(
            "    Donor groups", 0, len(demographic_buckets), last=-1
        )
        for group_index, (key, target_agents) in enumerate(
            demographic_buckets.items(), start=1
        ):
            source = pums_buckets.get(key)
            if not source:
                raise PopulationGenerationError(
                    f"PUMS has no adult donors for sex/age group {key}"
                )
            sampled = rng.choices(
                source,
                weights=[donor.weight for donor in source],
                k=len(target_agents),
            )
            for agent, donor in zip(target_agents, sampled):
                agent.pums_serial_number = donor.serial_number
                agent.pums_health_insured = donor.health_insured
                agent.is_worker = donor.is_worker
                agent.is_student = donor.is_student
                agent.school_level = donor.school_level
                agent.role = donor.role
            donor_progress = self._show_progress(
                "    Donor groups",
                group_index,
                len(demographic_buckets),
                last=donor_progress,
            )

        print("  Assigning residential buildings...", flush=True)
        home_count, residential_building_count = self._assign_homes(
            agents_by_tract,
            county=county,
            state=state,
            tract_geometries=tract_geometries,
            tract_housing_units={
                geoid: int(metadata.get("housing_units", len(agents_by_tract[geoid])))
                for geoid, metadata in tract_metadata.items()
            },
            rng=rng,
        )

        print("  Assigning health-insurance status...", flush=True)
        insurance_progress = self._show_progress(
            "    Agents", 0, len(all_agents), last=-1
        )
        expected_insured = sum(
            len(agents)
            * float(tract_metadata[geoid].get("insured_probability", 0.0))
            for geoid, agents in agents_by_tract.items()
        )
        insured_target = min(len(all_agents), max(0, round(expected_insured)))
        # Conditioning a weighted Bernoulli draw on the county-wide total
        # avoids severe rounding bias when a small sample spans many tracts.
        if insured_target <= len(all_agents) // 2:
            insurance_rank = heapq.nsmallest(
                insured_target,
                all_agents,
                key=lambda agent: -math.log(max(rng.random(), 1e-300))
                / (
                    self._probability_odds(
                        float(
                            tract_metadata[agent.tract_geoid].get(
                                "insured_probability", 0.0
                            )
                        )
                    )
                    * (2.0 if agent.pums_health_insured else 0.5)
                ),
            )
            for agent in insurance_rank:
                agent.health_insured = 1
        else:
            for agent in all_agents:
                agent.health_insured = 1
            uninsured_rank = heapq.nsmallest(
                len(all_agents) - insured_target,
                all_agents,
                key=lambda agent: -math.log(max(rng.random(), 1e-300))
                / (
                    (1.0 / self._probability_odds(
                        float(
                            tract_metadata[agent.tract_geoid].get(
                                "insured_probability", 0.0
                            )
                        )
                    ))
                    * (2.0 if not agent.pums_health_insured else 0.5)
                ),
            )
            for agent in uninsured_rank:
                agent.health_insured = 0
        self._show_progress(
            "    Agents", len(all_agents), len(all_agents), last=insurance_progress
        )

        print("  Assigning vaccination status...", flush=True)
        vaccination_progress = self._show_progress(
            "    Agents", 0, len(all_agents), last=-1
        )
        vaccination_controls: dict[str, dict[str, object]] = {}
        vaccinated_target = 0
        for county_fips in sorted(county_fipses):
            county_agents = [
                agent
                for geoid, agents in agents_by_tract.items()
                if geoid[2:5] == county_fips
                for agent in agents
            ]
            if not county_agents:
                continue
            vaccination_rate, vaccination_metric, vaccination_date = (
                self._load_cdc_vaccination_rate(state, county_fips)
            )
            vaccinated_target += self._assign_vaccination(
                county_agents, vaccination_rate, rng
            )
            vaccination_controls[county_fips] = {
                "rate": vaccination_rate,
                "metric": vaccination_metric,
                "date": vaccination_date,
                "agents": len(county_agents),
            }
        self._show_progress(
            "    Agents", len(all_agents), len(all_agents), last=vaccination_progress
        )

        print("  Assigning workplace locations...", flush=True)
        work_count, lodes_year, work_sources = self._assign_workplaces(
            agents_by_tract,
            state=state,
            county_fipses=county_fipses,
            tract_geometries=tract_geometries,
            rng=rng,
        )

        return {
            "pums_donors": sum(len(bucket) for bucket in pums_buckets.values()),
            "agents_with_home_id": home_count,
            "residential_buildings_used": residential_building_count,
            "home_locations_used": residential_building_count,
            **self._last_home_assignment,
            "workers_with_work_id": work_count,
            "insured_agents": sum(agent.health_insured for agent in all_agents),
            "vaccinated_agents": vaccinated_target,
            "vaccination_controls": vaccination_controls,
            "lodes_year": lodes_year,
            "work_assignment_sources": dict(work_sources),
        }

    def _load_pums_donors(
        self, state: str
    ) -> dict[tuple[str, str], list[_PumsDonor]]:
        state_fips = DatasetDownloader.STATE_FIPS[state]
        path = self._existing_data_path(
            Path("pums")
            / str(self.year)
            / f"acs5_pums_{self.year}_state_{state_fips}.json"
        )
        if not path.is_file():
            raise PopulationGenerationError(
                f"PUMS dataset is missing: {path}. Run "
                "DatasetDownloader.download_acs_pums first."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or len(payload) < 2:
            raise PopulationGenerationError(f"Malformed PUMS dataset: {path}")
        header = {name: index for index, name in enumerate(payload[0])}
        required = {
            "SERIALNO",
            "PWGTP",
            "AGEP",
            "SEX",
            "ESR",
            "SCH",
            "SCHG",
            "HICOV",
        }
        missing = sorted(required - header.keys())
        if missing:
            raise PopulationGenerationError(
                f"PUMS dataset lacks required variables: {', '.join(missing)}. "
                "Re-download it with overwrite=True."
            )

        def value(row: Sequence[object], column: str, default: object = "") -> object:
            index = header[column]
            return row[index] if index < len(row) else default

        households_with_children = {
            str(value(row, "SERIALNO"))
            for row in payload[1:]
            if self._safe_int(value(row, "AGEP"), -1) < 18
        }
        buckets: dict[tuple[str, str], list[_PumsDonor]] = defaultdict(list)
        for row in payload[1:]:
            age = self._safe_int(value(row, "AGEP"), -1)
            if age < 18:
                continue
            serial = str(value(row, "SERIALNO"))
            weight = max(1.0, self._safe_float(value(row, "PWGTP"), 1.0))
            sex_code = self._safe_int(value(row, "SEX"), 0)
            sex = "male" if sex_code == 1 else "female" if sex_code == 2 else ""
            if not sex:
                continue
            age_group = self._age_group(age)
            employment = self._safe_int(value(row, "ESR"), 0)
            enrolled = self._safe_int(value(row, "SCH"), 0) in {2, 3}
            worker = employment in {1, 2, 4, 5}
            if enrolled and worker:
                role = "student_worker"
            elif enrolled:
                role = "student"
            elif worker:
                role = "worker"
            elif employment == 3:
                role = "unemployed"
            elif age >= 65:
                role = "retired"
            elif serial in households_with_children:
                role = "homemaker"
            else:
                role = "not_in_labor_force"
            grade = self._safe_int(value(row, "SCHG"), 0)
            school_level = (
                "k12" if 1 <= grade <= 14 else "higher_education" if grade in {15, 16} else ""
            )
            buckets[(sex, age_group)].append(
                _PumsDonor(
                    serial_number=serial,
                    sex=sex,
                    age_group=age_group,
                    role=role,
                    is_worker=worker,
                    is_student=enrolled,
                    school_level=school_level,
                    health_insured=self._safe_int(value(row, "HICOV"), 2) == 1,
                    weight=weight,
                )
            )
        if not buckets:
            raise PopulationGenerationError("PUMS contains no usable adult records")
        return dict(buckets)

    def _assign_homes(
        self,
        agents_by_tract: Mapping[str, list[_SyntheticAgent]],
        *,
        county: str,
        state: str,
        tract_geometries: Mapping[str, Mapping[str, object]],
        rng: random.Random,
        tract_housing_units: Mapping[str, int] | None = None,
    ) -> tuple[int, int]:
        """Place simulated households in residential units within their tract.

        A person is never assigned by cycling through a short building list or
        scattered uniformly across a tract. A unit can hold one simulated
        adult household; incomplete public coverage is calibrated across real
        OSM residential building/address locations and labelled as such.
        """
        buildings_by_tract = self._load_residential_buildings(
            county, state, tract_geometries
        )
        all_buildings = [
            building
            for tract_buildings in buildings_by_tract.values()
            for building in tract_buildings
        ]
        if not all_buildings:
            raise PopulationGenerationError(
                "The OSM inventory contains no usable building or address locations"
            )
        total_agents = sum(len(agents) for agents in agents_by_tract.values())
        progress = self._show_progress("      Agents", 0, total_agents, last=-1)
        assigned = 0
        used: set[str] = set()
        households_created = 0
        calibrated_households = 0
        nearest_tract_proxy_households = 0
        for geoid, tract_agents in agents_by_tract.items():
            households = self._form_adult_households(tract_agents, rng)
            households_created += len(households)
            candidates = buildings_by_tract.get(geoid, [])
            if not candidates:
                nearest = self._nearest_buildings_for_tract(
                    geoid, all_buildings, tract_geometries
                )[0]
                candidates = [
                    _ResidentialBuilding(
                        nearest.home_id,
                        nearest.longitude,
                        nearest.latitude,
                        nearest.unit_capacity,
                        "osm_nearest_tract_proxy",
                    )
                ]
                nearest_tract_proxy_households += len(households)
            required_units = max(
                len(households),
                int((tract_housing_units or {}).get(geoid, len(households))),
            )
            units = self._calibrated_residential_units(candidates, required_units, rng)
            rng.shuffle(units)
            for household_number, household in enumerate(households, start=1):
                household_id = f"HH-{geoid}-{household_number:06d}"
                building, unit_number, source = units.pop()
                home_id = f"{building.home_id}-unit-{unit_number}"
                longitude, latitude = building.longitude, building.latitude
                if source == "osm_inventory_calibrated_unit":
                    calibrated_households += 1
                used.add(home_id)
                for person in household:
                    person.household_id = household_id
                    person.home_id = home_id
                    person.home_source = source
                    person.home_latitude = latitude
                    person.home_longitude = longitude
                    assigned += 1
            progress = self._show_progress(
                "      Agents", assigned, total_agents, last=progress
            )
        self._last_home_assignment = {
            "households_created": households_created,
            "osm_inventory_calibrated_households": calibrated_households,
            "nearest_tract_proxy_households": nearest_tract_proxy_households,
            "osm_residential_units_used": households_created,
        }
        return assigned, len(used)

    @staticmethod
    def _calibrated_residential_units(
        buildings: Sequence[_ResidentialBuilding],
        required_households: int,
        rng: random.Random,
    ) -> list[tuple[_ResidentialBuilding, int, str]]:
        """Create finite OSM-backed units, calibrated only when needed.

        Incomplete public OSM coverage must not turn into random points across a
        tract.  When documented building units are fewer than the modelled
        adult households, distribute a finite number of additional units across
        actual OSM building/address locations in proportion to their recorded
        capacity.  The output labels these calibrated assignments explicitly.
        """
        declared = sum(building.unit_capacity for building in buildings)
        if declared < 1:
            raise PopulationGenerationError("Residential inventory contains no usable units")
        extras = max(0, required_households - declared)
        weights = [building.unit_capacity for building in buildings]
        total_weight = sum(weights)
        additions = [math.floor(extras * weight / total_weight) for weight in weights]
        remainder = extras - sum(additions)
        if remainder:
            order = list(range(len(buildings)))
            rng.shuffle(order)
            order.sort(
                key=lambda index: extras * weights[index] / total_weight - additions[index],
                reverse=True,
            )
            for index in order[:remainder]:
                additions[index] += 1
        return [
            (
                building,
                unit_number,
                building.source
                if unit_number <= building.unit_capacity
                else (
                    "osm_inventory_calibrated_unit"
                    if building.source == "osm_residential_unit"
                    else f"{building.source}_calibrated"
                ),
            )
            for building, extra_units in zip(buildings, additions)
            for unit_number in range(1, building.unit_capacity + extra_units + 1)
        ]

    @staticmethod
    def _form_adult_households(
        agents: Sequence[_SyntheticAgent], rng: random.Random
    ) -> list[list[_SyntheticAgent]]:
        """Group adult agents into reproducible simulated households.

        The current public controls model adults only, so these are explicitly
        adult-household groups rather than inferred complete households with
        children.  The size distribution avoids placing every adult alone
        while retaining the original person-level demographic fit.
        """
        shuffled = list(agents)
        rng.shuffle(shuffled)
        households: list[list[_SyntheticAgent]] = []
        offset = 0
        while offset < len(shuffled):
            household_size = rng.choices(
                population=(1, 2, 3, 4), weights=(0.42, 0.35, 0.16, 0.07), k=1
            )[0]
            households.append(shuffled[offset : offset + household_size])
            offset += household_size
        return households

    def _load_residential_buildings(
        self,
        county: str,
        state: str,
        tract_geometries: Mapping[str, Mapping[str, object]],
    ) -> dict[str, list[_ResidentialBuilding]]:
        overture = self._load_overture_housing_locations(
            county, state, tract_geometries
        )
        if overture:
            return overture
        path = self._existing_data_path(
            Path("osm")
            / f"{self._safe_name(f'{county}_{state}')}_residential_buildings.osm.json"
        )
        if not path.is_file():
            raise PopulationGenerationError(
                f"OSM residential buildings are missing: {path}. Run "
                "DatasetDownloader.download_osm_residential_buildings first."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        elements = payload.get("elements", []) if isinstance(payload, dict) else []
        if not isinstance(elements, list):
            raise PopulationGenerationError(f"Malformed OSM dataset: {path}")

        nodes: dict[int, tuple[float, float]] = {}
        ways: dict[int, list[int]] = {}
        building_relations: list[Mapping[str, object]] = []
        for element in elements:
            if not isinstance(element, dict):
                continue
            identifier = self._safe_int(element.get("id"), -1)
            if identifier < 0:
                continue
            element_type = element.get("type")
            if element_type == "node":
                longitude = self._safe_float(element.get("lon"), math.nan)
                latitude = self._safe_float(element.get("lat"), math.nan)
                if math.isfinite(longitude) and math.isfinite(latitude):
                    nodes[identifier] = (longitude, latitude)
            elif element_type == "way":
                ways[identifier] = [
                    self._safe_int(node_id, -1)
                    for node_id in element.get("nodes", [])
                    if self._safe_int(node_id, -1) >= 0
                ]
            elif element_type == "relation" and self._is_residential_building(element):
                building_relations.append(element)

        relation_way_ids = {
            self._safe_int(member.get("ref"), -1)
            for relation in building_relations
            for member in relation.get("members", [])
            if isinstance(member, dict) and member.get("type") == "way"
        }
        candidates: list[_ResidentialBuilding] = []
        unclassified_candidates: list[_ResidentialBuilding] = []
        for element in elements:
            if not isinstance(element, dict) or element.get("type") != "node":
                continue
            identifier = self._safe_int(element.get("id"), -1)
            if identifier < 0 or not self._is_residential_address(element):
                continue
            longitude = self._safe_float(element.get("lon"), math.nan)
            latitude = self._safe_float(element.get("lat"), math.nan)
            if math.isfinite(longitude) and math.isfinite(latitude):
                candidates.append(
                    _ResidentialBuilding(
                        f"OSM-address-node-{identifier}", longitude, latitude
                    )
                )
        for element in elements:
            if not isinstance(element, dict) or element.get("type") != "way":
                continue
            identifier = self._safe_int(element.get("id"), -1)
            if (
                identifier < 0
                or identifier in relation_way_ids
                or not self._is_residential_building(element)
            ):
                continue
            point = self._osm_element_center(element, ways, nodes)
            if point is not None:
                building = _ResidentialBuilding(
                    f"OSM-way-{identifier}",
                    point[0],
                    point[1],
                    self._residential_unit_capacity(element, ways, nodes),
                )
                candidates.append(building)
        for relation in building_relations:
            identifier = self._safe_int(relation.get("id"), -1)
            point = self._osm_element_center(relation, ways, nodes)
            if identifier >= 0 and point is not None:
                candidates.append(
                    _ResidentialBuilding(
                        f"OSM-relation-{identifier}",
                        point[0],
                        point[1],
                        self._residential_unit_capacity(relation, ways, nodes),
                    )
                )

        # Some rural or lightly mapped tracts have no OSM feature confidently
        # tagged residential. Keep their real building footprints separate so
        # they are used only as a last, visible proxy for that same tract—not
        # as random synthetic coordinates or as candidates elsewhere.
        for element in elements:
            if not isinstance(element, dict) or element.get("type") != "way":
                continue
            identifier = self._safe_int(element.get("id"), -1)
            if identifier < 0 or self._is_residential_building(element):
                continue
            point = self._osm_element_center(element, ways, nodes)
            if point is not None:
                unclassified_candidates.append(
                    _ResidentialBuilding(
                        f"OSM-way-{identifier}", point[0], point[1], 1,
                        "osm_unclassified_building_proxy",
                    )
                )

        # A county can contain hundreds of thousands of OSM building footprints.
        # Index tract bounding boxes into small lon/lat grid cells so point-in-
        # polygon checks consider only nearby tracts rather than every tract.
        grid_size = 0.01
        tract_grid: dict[tuple[int, int], list[str]] = defaultdict(list)
        for geoid, geometry in tract_geometries.items():
            points = [
                point
                for ring in self._geometry_rings(geometry)
                for point in ring
            ]
            if not points:
                continue
            west = min(point[0] for point in points)
            east = max(point[0] for point in points)
            south = min(point[1] for point in points)
            north = max(point[1] for point in points)
            x_cells = range(
                math.floor(west / grid_size),
                math.floor(east / grid_size) + 1,
            )
            y_cells = range(
                math.floor(south / grid_size),
                math.floor(north / grid_size) + 1,
            )
            for x_cell in x_cells:
                for y_cell in y_cells:
                    tract_grid[(x_cell, y_cell)].append(geoid)

        by_tract: dict[str, list[_ResidentialBuilding]] = defaultdict(list)
        unclassified_by_tract: dict[str, list[_ResidentialBuilding]] = defaultdict(list)
        for building, destination in (
            *((building, by_tract) for building in candidates),
            *((building, unclassified_by_tract) for building in unclassified_candidates),
        ):
            cell = (
                math.floor(building.longitude / grid_size),
                math.floor(building.latitude / grid_size),
            )
            nearby_geometries = {
                geoid: tract_geometries[geoid]
                for geoid in tract_grid.get(cell, [])
            }
            geoid = self._tract_containing_point(
                (building.longitude, building.latitude), nearby_geometries
            )
            if geoid is not None:
                destination[geoid].append(building)
        for geoid, proxies in unclassified_by_tract.items():
            if not by_tract.get(geoid):
                by_tract[geoid].extend(proxies)
        return dict(by_tract)

    def _load_overture_housing_locations(
        self,
        county: str,
        state: str,
        tract_geometries: Mapping[str, Mapping[str, object]],
    ) -> dict[str, list[_ResidentialBuilding]]:
        """Build a Census-calibrated candidate inventory from Overture data."""
        safe_name = self._safe_name(f"{county}_{state}")
        building_path = self._existing_data_path(
            Path("overture") / f"{safe_name}_buildings.geojson"
        )
        address_path = self._existing_data_path(
            Path("overture") / f"{safe_name}_addresses.geojson"
        )
        if not building_path.is_file() or not address_path.is_file():
            return {}
        buildings = json.loads(building_path.read_text(encoding="utf-8")).get("features", [])
        addresses = json.loads(address_path.read_text(encoding="utf-8")).get("features", [])
        if not isinstance(buildings, list) or not isinstance(addresses, list):
            return {}
        cell_size = 0.001
        address_cells: set[tuple[int, int]] = set()
        for feature in addresses:
            point = self._geojson_point(feature.get("geometry") if isinstance(feature, dict) else None)
            if point is not None:
                address_cells.add((math.floor(point[0] / cell_size), math.floor(point[1] / cell_size)))
        residential = {"residential", "house", "apartments", "detached", "dwelling_house", "semi", "semidetached_house", "terrace", "bungalow", "cabin", "static_caravan", "dormitory"}
        non_residential = {"commercial", "industrial", "retail", "school", "university", "church", "warehouse", "office", "garage", "shed", "hospital", "hotel", "stadium", "hangar", "parking", "roof", "storage_tank", "factory", "farm", "barn"}
        tract_grid: dict[tuple[int, int], list[str]] = defaultdict(list)
        tract_cell_size = 0.01
        for geoid, geometry in tract_geometries.items():
            rings = self._geometry_rings(geometry)
            points = [point for ring in rings for point in ring]
            if not points:
                continue
            for x_cell in range(math.floor(min(p[0] for p in points) / tract_cell_size), math.floor(max(p[0] for p in points) / tract_cell_size) + 1):
                for y_cell in range(math.floor(min(p[1] for p in points) / tract_cell_size), math.floor(max(p[1] for p in points) / tract_cell_size) + 1):
                    tract_grid[(x_cell, y_cell)].append(geoid)
        by_tract: dict[str, list[_ResidentialBuilding]] = defaultdict(list)
        for feature in buildings:
            if not isinstance(feature, dict):
                continue
            point = self._geojson_point(feature.get("geometry"))
            properties = feature.get("properties", {})
            if point is None or not isinstance(properties, dict):
                continue
            building_class = str(properties.get("class") or "").casefold()
            subtype = str(properties.get("subtype") or "").casefold()
            cell = (math.floor(point[0] / cell_size), math.floor(point[1] / cell_size))
            has_address = any((cell[0] + dx, cell[1] + dy) in address_cells for dx in (-1, 0, 1) for dy in (-1, 0, 1))
            if building_class in non_residential or subtype in {"commercial", "industrial", "education", "religious", "medical"}:
                continue
            if building_class not in residential and subtype != "residential" and not has_address:
                continue
            nearby = {
                geoid: tract_geometries[geoid]
                for geoid in tract_grid.get(
                    (math.floor(point[0] / tract_cell_size), math.floor(point[1] / tract_cell_size)), []
                )
            }
            geoid = self._tract_containing_point(point, nearby)
            if geoid is None:
                continue
            source = "overture_residential_class" if building_class in residential or subtype == "residential" else "overture_address_supported"
            identifier = str(feature.get("id") or f"{point[0]:.7f}-{point[1]:.7f}")
            by_tract[geoid].append(_ResidentialBuilding(f"OVERTURE-{identifier}", point[0], point[1], 1, source))
        return dict(by_tract)

    @staticmethod
    def _geojson_point(geometry: object) -> tuple[float, float] | None:
        if not isinstance(geometry, dict):
            return None
        coordinates = geometry.get("coordinates")
        kind = geometry.get("type")
        if kind == "Point" and isinstance(coordinates, list) and len(coordinates) >= 2:
            try:
                return float(coordinates[0]), float(coordinates[1])
            except (TypeError, ValueError):
                return None
        if kind not in {"Polygon", "MultiPolygon"} or not isinstance(coordinates, list):
            return None
        ring = coordinates[0] if kind == "Polygon" else (coordinates[0][0] if coordinates and coordinates[0] else None)
        if not isinstance(ring, list) or not ring:
            return None
        try:
            points = [(float(point[0]), float(point[1])) for point in ring]
        except (IndexError, TypeError, ValueError):
            return None
        return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)

    @staticmethod
    def _is_residential_building(element: Mapping[str, object]) -> bool:
        tags = element.get("tags", {})
        if not isinstance(tags, dict):
            return False
        building_type = str(tags.get("building", "")).casefold()
        if building_type in {
            "house",
            "residential",
            "apartments",
            "detached",
            "semidetached_house",
            "terrace",
            "bungalow",
            "cabin",
            "static_caravan",
            "dormitory",
        }:
            return True
        if building_type != "yes":
            return False
        # Generic ``building=yes`` is frequently how individual homes are
        # mapped. Exclude clearly non-residential tagged features while keeping
        # untagged footprints as candidate housing inventory.
        disqualifying_tags = {
            "amenity", "shop", "office", "industrial", "craft", "tourism",
            "aeroway", "man_made", "power", "railway",
        }
        return not any(str(tags.get(key, "")).strip() for key in disqualifying_tags)

    @staticmethod
    def _is_residential_address(element: Mapping[str, object]) -> bool:
        """Accept a geocoded OSM address unless it is clearly non-residential."""
        tags = element.get("tags", {})
        if not isinstance(tags, dict) or not str(tags.get("addr:housenumber", "")).strip():
            return False
        disqualifying_tags = {
            "amenity", "shop", "office", "industrial", "craft", "tourism",
            "aeroway", "man_made", "power", "railway",
        }
        return not any(str(tags.get(key, "")).strip() for key in disqualifying_tags)

    @classmethod
    def _residential_unit_capacity(
        cls,
        element: Mapping[str, object],
        ways: Mapping[int, Sequence[int]],
        nodes: Mapping[int, tuple[float, float]],
    ) -> int:
        """Estimate dwelling units without treating a building as unlimited.

        OSM does not provide a nationwide housing-unit attribute. Explicit
        flats tags are preferred; otherwise footprint area and levels provide a
        conservative estimate for multi-unit residential buildings.
        """
        tags = element.get("tags", {})
        if not isinstance(tags, dict):
            return 1
        for key in ("building:flats", "addr:flats", "flats"):
            value = cls._safe_int(tags.get(key), 0)
            if value > 0:
                return min(value, 500)
        building_type = str(tags.get("building", "")).casefold()
        if building_type in {"house", "detached", "semidetached_house", "terrace", "bungalow", "cabin"}:
            return 1
        levels = max(1, min(cls._safe_int(tags.get("building:levels"), 1), 100))
        area = cls._osm_element_area_square_meters(element, ways, nodes)
        if area <= 0:
            return 8 if building_type in {"apartments", "dormitory"} else 1
        target_square_meters_per_unit = 85.0 if building_type in {"apartments", "dormitory"} else 120.0
        minimum = 2 if building_type in {"apartments", "dormitory"} else 1
        return min(500, max(minimum, math.ceil(area * levels / target_square_meters_per_unit)))

    @classmethod
    def _osm_element_area_square_meters(
        cls,
        element: Mapping[str, object],
        ways: Mapping[int, Sequence[int]],
        nodes: Mapping[int, tuple[float, float]],
    ) -> float:
        if element.get("type") != "way":
            return 0.0
        node_ids = ways.get(cls._safe_int(element.get("id"), -1), [])
        points = [nodes[node_id] for node_id in node_ids if node_id in nodes]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if len(points) < 3:
            return 0.0
        latitude = sum(point[1] for point in points) / len(points)
        longitude = sum(point[0] for point in points) / len(points)
        meters_per_degree_latitude = 111_132.0
        meters_per_degree_longitude = 111_320.0 * math.cos(math.radians(latitude))
        projected = [
            (
                (point[0] - longitude) * meters_per_degree_longitude,
                (point[1] - latitude) * meters_per_degree_latitude,
            )
            for point in points
        ]
        return abs(sum(
            first[0] * second[1] - second[0] * first[1]
            for first, second in zip(projected, [*projected[1:], projected[0]])
        )) / 2.0

    @classmethod
    def _osm_element_center(
        cls,
        element: Mapping[str, object],
        ways: Mapping[int, Sequence[int]],
        nodes: Mapping[int, tuple[float, float]],
    ) -> tuple[float, float] | None:
        center = element.get("center")
        if isinstance(center, dict):
            longitude = cls._safe_float(center.get("lon"), math.nan)
            latitude = cls._safe_float(center.get("lat"), math.nan)
            if math.isfinite(longitude) and math.isfinite(latitude):
                return longitude, latitude

        node_ids: list[int] = []
        if element.get("type") == "way":
            node_ids.extend(ways.get(cls._safe_int(element.get("id"), -1), []))
        elif element.get("type") == "relation":
            for member in element.get("members", []):
                if isinstance(member, dict) and member.get("type") == "way":
                    node_ids.extend(ways.get(cls._safe_int(member.get("ref"), -1), []))
        points = [nodes[node_id] for node_id in node_ids if node_id in nodes]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if not points:
            return None
        return (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )

    @classmethod
    def _nearest_buildings_for_tract(
        cls,
        geoid: str,
        buildings: Sequence[_ResidentialBuilding],
        tract_geometries: Mapping[str, Mapping[str, object]],
    ) -> list[_ResidentialBuilding]:
        rings = cls._geometry_rings(tract_geometries.get(geoid, {}))
        if not rings or not rings[0]:
            return list(buildings)
        ring = rings[0]
        center = (
            sum(point[0] for point in ring) / len(ring),
            sum(point[1] for point in ring) / len(ring),
        )
        nearest = min(
            buildings,
            key=lambda building: (
                (building.longitude - center[0]) ** 2
                + (building.latitude - center[1]) ** 2
            ),
        )
        return [nearest]

    def _load_cdc_vaccination_rate(
        self, state: str, county_fips: str
    ) -> tuple[float, str, str]:
        candidates = sorted(
            self._glob_data(
                "vaccination", f"cdc_county_vaccination_{state.upper()}_*.csv"
            ),
            reverse=True,
        )
        if not candidates:
            raise PopulationGenerationError(
                "CDC county vaccination data is missing. Run "
                "DatasetDownloader.download_cdc_county_vaccination first."
            )
        target_fips = f"{DatasetDownloader.STATE_FIPS[state]}{county_fips}"
        preferred_metrics = (
            "administered_dose1_recip_18pluspop_pct",
            "series_complete_18pluspop_pct",
        )
        for path in candidates:
            with path.open(encoding="utf-8-sig", newline="") as source:
                for row in csv.DictReader(source):
                    if str(row.get("fips", "")).zfill(5) != target_fips:
                        continue
                    for metric in preferred_metrics:
                        value = self._safe_float(row.get(metric), -1.0)
                        if value >= 0:
                            date = str(row.get("date", "")).split("T", 1)[0]
                            return min(1.0, value / 100.0), metric, date
        raise PopulationGenerationError(
            f"CDC vaccination data has no adult control for county FIPS {target_fips}"
        )

    @classmethod
    def _assign_vaccination(
        cls,
        agents: Sequence[_SyntheticAgent],
        vaccination_rate: float,
        rng: random.Random,
    ) -> int:
        target = min(len(agents), max(0, round(len(agents) * vaccination_rate)))
        selected = heapq.nsmallest(
            target,
            agents,
            key=lambda agent: -math.log(max(rng.random(), 1e-300))
            / (4.0 if cls._as_int(agent.donor.raw.get("vaccine")) else 1.0),
        )
        for agent in agents:
            agent.vaccinated = 0
        for agent in selected:
            agent.vaccinated = 1
        return target

    def _assign_workplaces(
        self,
        agents_by_tract: Mapping[str, list[_SyntheticAgent]],
        *,
        state: str,
        county_fipses: set[str],
        tract_geometries: Mapping[str, Mapping[str, object]],
        rng: random.Random,
    ) -> tuple[int, int, Mapping[str, int]]:
        candidates = sorted(
            self._glob_data(
                "lodes",
                f"*/{state.upper()}/{state.lower()}_od_main_JT00_*.csv.gz",
            ),
            key=lambda path: self._safe_int(path.parents[1].name, 0),
            reverse=True,
        )
        if not candidates:
            raise PopulationGenerationError(
                "LODES origin-destination data is missing. Run "
                "DatasetDownloader.download_lodes first."
            )
        path = candidates[0]
        tract_geoids = set(agents_by_tract)
        state_fips = DatasetDownloader.STATE_FIPS[state]
        flows: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        flow_sources: dict[str, str] = {}
        county_flows: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        unmatched: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        print("    Loading LODES workplace flows...", flush=True)
        with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                home_block = str(row.get("h_geocode", ""))
                home_county = home_block[2:5]
                if (
                    not home_block.startswith(state_fips)
                    or home_county not in county_fipses
                ):
                    continue
                home_tract = home_block[:11]
                work_block = str(row.get("w_geocode", ""))
                jobs = self._safe_float(row.get("S000"), 0.0)
                if len(work_block) == 15 and jobs > 0:
                    county_flows[home_county][work_block] += jobs
                    if home_tract in tract_geoids:
                        flows[home_tract][work_block] += jobs
                        flow_sources[home_tract] = "home_tract_flow"
                    else:
                        unmatched[home_block][work_block] += jobs
        if not any(county_flows.values()):
            raise PopulationGenerationError(
                f"LODES contains no workplace flows for the selected counties: {path}"
            )

        xwalk_path = path.parent / f"{state.lower()}_xwalk.csv.gz"
        if xwalk_path.is_file() and unmatched:
            print("    Resolving unmatched flows with the Census crosswalk...", flush=True)
            with gzip.open(xwalk_path, "rt", encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                fields = set(reader.fieldnames or [])
                block_field = next(
                    (
                        field
                        for field in ("tabblk2020", "tabblk2010", "tabblk")
                        if field in fields
                    ),
                    None,
                )
                if block_field and {"blklatdd", "blklondd"} <= fields:
                    for row in reader:
                        home_block = str(row.get(block_field, ""))
                        block_flows = unmatched.get(home_block)
                        if not block_flows:
                            continue
                        point = (
                            self._safe_float(row.get("blklondd"), math.nan),
                            self._safe_float(row.get("blklatdd"), math.nan),
                        )
                        if not all(math.isfinite(value) for value in point):
                            continue
                        mapped_tract = self._tract_containing_point(
                            point, tract_geometries
                        )
                        if (
                            mapped_tract is None
                            or flow_sources.get(mapped_tract) == "home_tract_flow"
                        ):
                            continue
                        for work_block, jobs in block_flows.items():
                            flows[mapped_tract][work_block] += jobs
                        flow_sources[mapped_tract] = "crosswalk"

        tracts_with_flows = [geoid for geoid in tract_geoids if flows.get(geoid)]
        nearby_sources: dict[str, tuple[str, str]] = {}
        print("    Preparing workplace-flow fallbacks...", flush=True)
        for geoid in tract_geoids:
            if flows.get(geoid) or not tracts_with_flows:
                continue
            adjacent = [
                candidate
                for candidate in tracts_with_flows
                if candidate[2:5] == geoid[2:5]
                if self._geometries_intersect(
                    tract_geometries.get(geoid, {}),
                    tract_geometries.get(candidate, {}),
                )
            ]
            same_county_sources = [
                candidate
                for candidate in tracts_with_flows
                if candidate[2:5] == geoid[2:5]
            ]
            source_geoid = self._nearest_tract(
                geoid, adjacent or same_county_sources, tract_geometries
            )
            if source_geoid:
                assignment_source = (
                    "adjacent_tract_flow" if adjacent else "nearby_tract_flow"
                )
                nearby_sources[geoid] = source_geoid, assignment_source

        assigned = 0
        total_workers = sum(
            agent.is_worker
            for agents in agents_by_tract.values()
            for agent in agents
        )
        print("    Assigning workers to workplace locations...", flush=True)
        worker_progress = self._show_progress(
            "      Workers", 0, total_workers, last=-1
        )
        assignment_counts: dict[str, int] = defaultdict(int)
        for geoid, agents in agents_by_tract.items():
            workers = [agent for agent in agents if agent.is_worker]
            if not workers:
                continue
            tract_flows = flows.get(geoid)
            if tract_flows:
                destinations = list(tract_flows)
                weights = list(tract_flows.values())
                assignment_source = flow_sources.get(geoid, "home_tract_flow")
            elif geoid in nearby_sources:
                source_geoid, assignment_source = nearby_sources[geoid]
                nearby_flows = flows[source_geoid]
                destinations = list(nearby_flows)
                weights = list(nearby_flows.values())
            else:
                fallback = county_flows.get(geoid[2:5], {})
                if not fallback:
                    raise PopulationGenerationError(
                        "LODES contains no workplace flows for workers in county "
                        f"FIPS {state_fips}{geoid[2:5]}"
                    )
                fallback_destinations = list(fallback)
                fallback_weights = list(fallback.values())
                destinations = fallback_destinations
                weights = fallback_weights
                assignment_source = "county_fallback"
            sampled = rng.choices(destinations, weights=weights, k=len(workers))
            for agent, work_block in zip(workers, sampled):
                # A LODES workplace Census block is a stable activity-location
                # ID without inventing an employer not present in public data.
                agent.work_id = f"LODES-{work_block}"
                agent.work_assignment_source = assignment_source
                assigned += 1
                assignment_counts[assignment_source] += 1
            worker_progress = self._show_progress(
                "      Workers", assigned, total_workers, last=worker_progress
            )
        return assigned, self._safe_int(path.parents[1].name, 0), assignment_counts

    @classmethod
    def _tract_containing_point(
        cls,
        point: tuple[float, float],
        tract_geometries: Mapping[str, Mapping[str, object]],
    ) -> str | None:
        for geoid, geometry in tract_geometries.items():
            if any(cls._point_in_ring(point, ring) for ring in cls._geometry_rings(geometry)):
                return geoid
        return None

    @classmethod
    def _nearest_tract(
        cls,
        target: str,
        candidates: Sequence[str],
        tract_geometries: Mapping[str, Mapping[str, object]],
    ) -> str | None:
        def centroid(geoid: str) -> tuple[float, float] | None:
            rings = cls._geometry_rings(tract_geometries.get(geoid, {}))
            if not rings:
                return None
            ring = rings[0]
            return (
                sum(point[0] for point in ring) / len(ring),
                sum(point[1] for point in ring) / len(ring),
            )

        target_centroid = centroid(target)
        if target_centroid is None:
            return None
        ranked = []
        for candidate in candidates:
            candidate_centroid = centroid(candidate)
            if candidate_centroid is None:
                continue
            distance = (
                (target_centroid[0] - candidate_centroid[0]) ** 2
                + (target_centroid[1] - candidate_centroid[1]) ** 2
            )
            ranked.append((distance, candidate))
        return min(ranked)[1] if ranked else None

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

    def _load_county_boundary(
        self, county: str, state: str
    ) -> Mapping[str, object]:
        """Load the administrative polygon for one US county."""
        relative = Path("osm") / f"{self._safe_name(f'{county}_{state}')}_boundary.json"
        cache_path = self._existing_data_path(relative)
        payload: object | None = None
        if cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if not self._boundary_result(payload):
            query = urlencode(
                {
                    "q": f"{county}, {state}, United States",
                    "format": "jsonv2",
                    "limit": 5,
                    "countrycodes": "us",
                    "addressdetails": 1,
                    "polygon_geojson": 1,
                    "dedupe": 0,
                }
            )
            payload = self._request_json(f"{self.NOMINATIM_URL}?{query}")
            cache_path = self._data_candidates(relative)[0]
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        result = self._boundary_result(payload)
        if result is None:
            raise PopulationGenerationError(
                f"Nominatim returned no administrative polygon for {county}, {state}"
            )
        return result["geojson"]

    @staticmethod
    def _boundary_result(payload: object) -> Mapping[str, object] | None:
        if not isinstance(payload, list):
            return None
        for result in payload:
            if not isinstance(result, dict):
                continue
            geometry = result.get("geojson")
            if isinstance(geometry, dict) and geometry.get("type") in {
                "Polygon",
                "MultiPolygon",
            }:
                return result
        return None

    @staticmethod
    def _point_boundary_result(
        payload: object, city: str
    ) -> Mapping[str, object] | None:
        """Turn an exact Nominatim point result into its supplied local extent.

        Small US places (hamlets, unincorporated communities, and some CDPs)
        are often mapped as a point rather than an administrative polygon.
        Nominatim supplies a bounding box for those results, which is the
        narrowest reliable local boundary available without expanding the
        synthetic population to the whole county.
        """
        if not isinstance(payload, list):
            return None
        wanted_name = city.strip().casefold()
        for candidate in payload:
            if not isinstance(candidate, dict):
                continue
            name = candidate.get("name")
            geometry = candidate.get("geojson")
            bounding_box = candidate.get("boundingbox")
            if (
                not isinstance(name, str)
                or name.strip().casefold() != wanted_name
                or not isinstance(geometry, dict)
                or geometry.get("type") != "Point"
                or not isinstance(bounding_box, list)
                or len(bounding_box) != 4
            ):
                continue
            try:
                south, north, west, east = (
                    float(value) for value in bounding_box
                )
            except (TypeError, ValueError):
                continue
            if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
                continue
            result = dict(candidate)
            result["geojson"] = {
                "type": "Polygon",
                "coordinates": [
                    [
                        [west, south],
                        [east, south],
                        [east, north],
                        [west, north],
                        [west, south],
                    ]
                ],
            }
            return result
        return None

    def _load_tract_geometries(
        self, county: str, state: str
    ) -> dict[str, Mapping[str, object]]:
        relative = (
            Path("geography")
            / str(self.year)
            / f"{self._safe_name(f'{county}_{state}')}_tracts.geojson"
        )
        path = self._existing_data_path(relative)
        if not path.is_file():
            raise PopulationGenerationError(
                f"Census tract geometry is missing: {path}. Run "
                "DatasetDownloader.download_census_tract_geometries first."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        features = payload.get("features", []) if isinstance(payload, dict) else []
        geometries: dict[str, Mapping[str, object]] = {}
        for feature in features:
            if not isinstance(feature, dict):
                continue
            properties = feature.get("properties", {})
            geometry = feature.get("geometry")
            if not isinstance(properties, dict) or not isinstance(geometry, dict):
                continue
            geoid = str(
                properties.get("GEOID")
                or properties.get("GEOID20")
                or properties.get("geoid")
                or ""
            )
            if len(geoid) == 11:
                geometries[geoid] = geometry
        if not geometries:
            raise PopulationGenerationError(f"No tract geometries were found in {path}")
        return geometries

    @staticmethod
    def _geometry_rings(geometry: Mapping[str, object]) -> list[list[tuple[float, float]]]:
        geometry_type = geometry.get("type")
        coordinates = geometry.get("coordinates")
        if not isinstance(coordinates, list):
            return []
        polygons = coordinates if geometry_type == "MultiPolygon" else [coordinates]
        if geometry_type not in {"Polygon", "MultiPolygon"}:
            return []
        rings: list[list[tuple[float, float]]] = []
        for polygon in polygons:
            if not isinstance(polygon, list) or not polygon:
                continue
            exterior = polygon[0]
            if not isinstance(exterior, list):
                continue
            try:
                ring = [(float(point[0]), float(point[1])) for point in exterior]
            except (IndexError, TypeError, ValueError):
                continue
            if len(ring) >= 3:
                rings.append(ring)
        return rings

    @classmethod
    def _geometries_intersect(
        cls, left: Mapping[str, object], right: Mapping[str, object]
    ) -> bool:
        return any(
            cls._rings_intersect(left_ring, right_ring)
            for left_ring in cls._geometry_rings(left)
            for right_ring in cls._geometry_rings(right)
        )

    @classmethod
    def _geometries_overlap(
        cls, left: Mapping[str, object], right: Mapping[str, object]
    ) -> bool:
        """Return whether polygon interiors overlap with positive area.

        Boundary-only contact is excluded so a county does not acquire tracts
        from an adjacent county merely because their borders touch.
        """

        return any(
            cls._rings_overlap(left_ring, right_ring)
            for left_ring in cls._geometry_rings(left)
            for right_ring in cls._geometry_rings(right)
        )

    @classmethod
    def _rings_overlap(
        cls,
        left: Sequence[tuple[float, float]],
        right: Sequence[tuple[float, float]],
    ) -> bool:
        if any(cls._point_strictly_in_ring(point, right) for point in left):
            return True
        if any(cls._point_strictly_in_ring(point, left) for point in right):
            return True
        left_center = cls._ring_mean(left)
        right_center = cls._ring_mean(right)
        between_centers = (
            (left_center[0] + right_center[0]) / 2.0,
            (left_center[1] + right_center[1]) / 2.0,
        )
        if cls._point_strictly_in_ring(
            between_centers, left
        ) and cls._point_strictly_in_ring(between_centers, right):
            return True
        left_edges = list(zip(left, [*left[1:], left[0]]))
        right_edges = list(zip(right, [*right[1:], right[0]]))
        return any(
            cls._segments_cross(a1, a2, b1, b2)
            for a1, a2 in left_edges
            for b1, b2 in right_edges
        )

    @staticmethod
    def _ring_mean(
        ring: Sequence[tuple[float, float]],
    ) -> tuple[float, float]:
        points = list(ring)
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        return (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )

    @classmethod
    def _rings_intersect(
        cls,
        left: Sequence[tuple[float, float]],
        right: Sequence[tuple[float, float]],
    ) -> bool:
        def bounds(ring: Sequence[tuple[float, float]]) -> tuple[float, float, float, float]:
            xs = [point[0] for point in ring]
            ys = [point[1] for point in ring]
            return min(xs), min(ys), max(xs), max(ys)

        a = bounds(left)
        b = bounds(right)
        if a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]:
            return False
        if cls._point_in_ring(left[0], right) or cls._point_in_ring(right[0], left):
            return True
        left_edges = list(zip(left, [*left[1:], left[0]]))
        right_edges = list(zip(right, [*right[1:], right[0]]))
        return any(
            cls._segments_intersect(a1, a2, b1, b2)
            for a1, a2 in left_edges
            for b1, b2 in right_edges
        )

    @staticmethod
    def _point_in_ring(
        point: tuple[float, float], ring: Sequence[tuple[float, float]]
    ) -> bool:
        x, y = point
        inside = False
        previous = ring[-1]
        for current in ring:
            x1, y1 = previous
            x2, y2 = current
            cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
            if abs(cross) < 1e-12 and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
                return True
            if (y1 > y) != (y2 > y):
                intersection_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
                if x <= intersection_x:
                    inside = not inside
            previous = current
        return inside

    @classmethod
    def _point_strictly_in_ring(
        cls,
        point: tuple[float, float],
        ring: Sequence[tuple[float, float]],
    ) -> bool:
        if cls._point_on_ring(point, ring):
            return False
        return cls._point_in_ring(point, ring)

    @staticmethod
    def _point_on_ring(
        point: tuple[float, float],
        ring: Sequence[tuple[float, float]],
    ) -> bool:
        x, y = point
        for start, end in zip(ring, [*ring[1:], ring[0]]):
            cross = (x - start[0]) * (end[1] - start[1]) - (
                y - start[1]
            ) * (end[0] - start[0])
            if (
                abs(cross) < 1e-12
                and min(start[0], end[0]) <= x <= max(start[0], end[0])
                and min(start[1], end[1]) <= y <= max(start[1], end[1])
            ):
                return True
        return False

    @staticmethod
    def _segments_cross(
        a1: tuple[float, float],
        a2: tuple[float, float],
        b1: tuple[float, float],
        b2: tuple[float, float],
    ) -> bool:
        def orientation(
            p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]
        ) -> float:
            return (q[0] - p[0]) * (r[1] - p[1]) - (
                q[1] - p[1]
            ) * (r[0] - p[0])

        values = (
            orientation(a1, a2, b1),
            orientation(a1, a2, b2),
            orientation(b1, b2, a1),
            orientation(b1, b2, a2),
        )
        return values[0] * values[1] < 0 and values[2] * values[3] < 0

    @staticmethod
    def _segments_intersect(
        a1: tuple[float, float],
        a2: tuple[float, float],
        b1: tuple[float, float],
        b2: tuple[float, float],
    ) -> bool:
        def orientation(
            p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]
        ) -> float:
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

        values = (
            orientation(a1, a2, b1),
            orientation(a1, a2, b2),
            orientation(b1, b2, a1),
            orientation(b1, b2, a2),
        )
        if values[0] * values[1] < 0 and values[2] * values[3] < 0:
            return True
        for value, point, start, end in (
            (values[0], b1, a1, a2),
            (values[1], b2, a1, a2),
            (values[2], a1, b1, b2),
            (values[3], a2, b1, b2),
        ):
            if abs(value) < 1e-12 and min(start[0], end[0]) <= point[0] <= max(start[0], end[0]) and min(start[1], end[1]) <= point[1] <= max(start[1], end[1]):
                return True
        return False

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

    @staticmethod
    def _county_fips_from_tracts(tract_geoids: Iterable[str]) -> str:
        county_fips = {
            str(geoid)[2:5]
            for geoid in tract_geoids
            if len(str(geoid)) >= 5
        }
        if len(county_fips) != 1:
            raise PopulationGenerationError(
                "The city boundary spans multiple county-equivalents and its "
                "Nominatim result does not identify one"
            )
        return next(iter(county_fips))

    @staticmethod
    def _county_name_for_fips(
        county_fips: str, age_rows: Iterable[Mapping[str, object]]
    ) -> str:
        names = {
            str(row.get("NAME", "")).split(",")[-2].strip()
            for row in age_rows
            if str(row.get("county", "")).zfill(3) == county_fips
            and len(str(row.get("NAME", "")).split(",")) >= 3
        }
        if len(names) != 1:
            raise PopulationGenerationError(
                f"County FIPS {county_fips!r} could not be matched to the ACS files"
            )
        return next(iter(names))

    @staticmethod
    def _independent_city_county(
        city: str, age_rows: Iterable[Mapping[str, object]]
    ) -> tuple[str, str] | None:
        def normalized(value: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", value.casefold())

        city_key = normalized(city)
        candidates: dict[str, str] = {}
        for row in age_rows:
            parts = [part.strip() for part in str(row.get("NAME", "")).split(",")]
            if len(parts) < 3 or not row.get("county"):
                continue
            county_name = parts[-2]
            city_name = re.sub(r"\bcity$", "", county_name, flags=re.IGNORECASE).strip()
            if (
                county_name.casefold().endswith(" city")
                and normalized(city_name) == city_key
            ):
                candidates[str(row["county"]).zfill(3)] = county_name
        if len(candidates) == 1:
            county_fips, county_name = next(iter(candidates.items()))
            return county_name, county_fips
        return None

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
) -> Path:
    """Programmatic entry point for synthetic population generation."""

    generator = SyntheticPopulationGenerator(data_dir=data_dir, seed=seed)
    return generator.generate(county, state, population)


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
    args = parser.parse_args()
    output = main(
        args.county,
        args.state,
        args.population,
        data_dir=args.data_dir,
        seed=args.seed,
    )
    print(output)


if __name__ == "__main__":
    _cli()
