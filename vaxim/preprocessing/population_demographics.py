"""PopulationDemographics: internal implementation used by SyntheticPopulationGenerator."""
from __future__ import annotations
import heapq
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence
from .data_downloader import DatasetDownloader
from .population_types import PopulationGenerationError, _PumsDonor, _SyntheticAgent


class PopulationDemographics:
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
