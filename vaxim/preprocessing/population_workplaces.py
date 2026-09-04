"""PopulationWorkplaces: internal implementation used by SyntheticPopulationGenerator."""
from __future__ import annotations
import csv
import gzip
import heapq
import math
import random
from collections import defaultdict
from typing import Mapping, Sequence
from .data_downloader import DatasetDownloader
from .population_types import PopulationGenerationError, _SyntheticAgent


class PopulationWorkplaces:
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
