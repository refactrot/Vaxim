"""Opt-in reuse of complete scenario artifacts for live demonstrations.

The ordinary workflow intentionally creates a fresh artifact graph for every
scenario.  ``VAXIM_DEMO_CACHE=1`` changes only that presentation behaviour:
when a compatible, complete artifact exists in another saved scenario, its
files are registered in the current scenario instead of being recomputed.
Computational outputs are not treated as fresh model runs. Population views
are rendered from cached population/point data using the current map template.
"""

from __future__ import annotations

import os
import csv
import json
import re
import hashlib
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

from .candidates import import_frontier_csv
from .scenario import Artifact, BehaviorModelArtifact, PlacementCandidate, RouteArtifact, Scenario, ScenarioStore, SimulationArtifact

if TYPE_CHECKING:
    from .operations import TriangleRequest
    from .operations import UptakeRequest


DEMO_CACHE_ENV = "VAXIM_DEMO_CACHE"
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def enabled() -> bool:
    """Whether the explicit demonstration artifact cache is enabled."""

    load_dotenv()
    return os.getenv(DEMO_CACHE_ENV, "").strip().casefold() in _TRUE_VALUES


def cached_location_matches(message: str, directory: str | Path = ".vaxim/scenarios") -> list[dict]:
    """Resolve an explicitly named place from saved geography, never guess a state."""
    if not enabled():
        return []
    matches = set()
    root = Path(directory)
    for path in (*root.glob("*.json"), *(root / ".artifact_cache").glob("*.json")):
        try:
            request = json.loads(path.read_text(encoding="utf-8"))["request"]
            city, state = request.get("city"), request.get("state")
            if not city or not state:
                continue
            bare = re.sub(r"\s+(?:County|City)$", "", city, flags=re.I)
            if re.search(r"\b" + re.escape(bare) + r"\b", message, re.I):
                matches.add((bare, state))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return [{"city": city, "state": state} for city, state in sorted(matches)]


def _same_location(left: Scenario, right: Scenario) -> bool:
    return (
        (left.request.city or "").casefold() == (right.request.city or "").casefold()
        and (left.request.state or "").casefold() == (right.request.state or "").casefold()
        and left.request.geography_scope == right.request.geography_scope
    )


def _paths_exist(artifact: Artifact) -> bool:
    paths = ({"csv": artifact.paths["csv"]} if artifact.kind == "synthetic_population" and artifact.paths.get("csv")
             else artifact.paths)
    return bool(paths) and all(
        Path(path).is_dir() or (Path(path).is_file() and Path(path).stat().st_size > 0)
        for path in paths.values()
    )


@lru_cache(maxsize=128)
def _file_digest(path: str, size: int, modified: int) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_digest(path: str | Path) -> str:
    """Hash inputs once per file revision, including large population datasets."""
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return _file_digest(str(resolved), stat.st_size, stat.st_mtime_ns)


def simulation_cache_key(scenario: Scenario, request: "UptakeRequest", kind: str) -> dict:
    """Identify the actual inputs and scheduled capacities, never the chat reply."""
    from dataclasses import asdict
    from vaxim.abm.comparison import scheduled_outlets
    from vaxim.abm.vaccination import VaccinationOutlet

    candidate = scenario.candidates[scenario.selected_candidate_id]
    route = next((item for item in reversed(list(scenario.routes.values()))
                  if item.candidate_id == candidate.id), None)
    days = request.days or scenario.request.planning_horizon_days
    outlets = [VaccinationOutlet(**item) for item in request.outlets]
    inputs = {"population": file_digest(request.population_csv), "model": file_digest(request.behavior_model_path)}
    if route is not None:
        route_path = scenario.artifacts[route.artifact_id].paths["json"]
        inputs["route"] = file_digest(route_path)
        outlets = scheduled_outlets(outlets, Path(route_path), days)
    elif kind == "infection_comparison":
        raise ValueError("Route the selected plan before comparing infection outcomes.")
    mobility = next((item for item in reversed(list(scenario.artifacts.values()))
                     if item.kind == "weekly_mobility"), None)
    if mobility is None:
        raise ValueError("Prepare weekly mobility before simulation.")
    inputs["pois"] = file_digest(mobility.paths["poi_csv"])
    abm = Path(__file__).resolve().parents[1] / "abm"
    for name in ("comparison.py", "vaccination.py", "runner.py", "integrated_vaccination.py", "config/need_mobility.yaml"):
        inputs[name] = file_digest(abm / name)
    if kind == "uptake_simulation":
        place_key = re.sub(r"[^\w]+", "_", f"{scenario.request.city}_{scenario.request.state}").strip("_")
        roads = next(Path("data/web/osm").glob(f"{place_key}*road_edges.csv"), None)
        if roads is not None:
            inputs["roads"] = file_digest(roads)
    key = {
        "schema": 1, "kind": kind, "city": scenario.request.city, "state": scenario.request.state,
        "scope": scenario.request.geography_scope, "disease": scenario.request.outbreak,
        "candidate": candidate.id, "site_ids": sorted(candidate.site_ids), "days": days,
        "seeds": list(range(5)) if kind == "infection_comparison" else request.seeds,
        "inputs": inputs, "outlets": [asdict(item) for item in outlets],
    }
    return json.loads(json.dumps(key))


def reuse_simulation(scenario: Scenario, store: ScenarioStore, request: "UptakeRequest", kind: str) -> Artifact | None:
    if not enabled():
        return None
    key = simulation_cache_key(scenario, request, kind)
    for source in (scenario, *(_sources(store, scenario) or ())):
        for artifact in reversed(list(source.artifacts.values())):
            if (artifact.kind != kind or artifact.summary.get("demo_cache_key") != key
                    or not _paths_exist(artifact)):
                continue
            if source is scenario:
                return artifact
            inputs = [item.id for item in scenario.artifacts.values()
                      if item.kind in {"synthetic_population", "weekly_mobility", "route_plan", "vaccination_behavior_model"}]
            copied = scenario.add_artifact(_cached_artifact(artifact, input_artifact_ids=inputs))
            if kind == "uptake_simulation":
                model_id = next(reversed(scenario.behavior_models), "external")
                simulation = SimulationArtifact(artifact_id=copied.id, candidate_id=scenario.selected_candidate_id,
                                                behavior_model_id=model_id)
                scenario.simulations[simulation.id] = simulation
            return copied
    return None


def _compatible_population(artifact: Artifact, target: Scenario) -> bool:
    """A default plan must not inherit a custom-sized or wrong-place sample."""

    if artifact.kind != "synthetic_population" or not _paths_exist(artifact):
        return False
    if artifact.summary.get("population_size") not in (None, "default"):
        return False
    place = artifact.summary.get("county") or artifact.summary.get("city")
    state = artifact.summary.get("state")
    return bool(
        (not place or str(place).casefold() == (target.request.city or "").casefold())
        and (not state or str(state).upper() == (target.request.state or "").upper())
    )


def _sources(store: ScenarioStore, target: Scenario):
    """Yield matching saved scenarios, newest first, excluding the active one."""

    if not enabled() or not store.directory.is_dir():
        return
    paths = [*store.directory.glob("*.json"), *(store.directory / ".artifact_cache").glob("*.json")]
    for path in sorted(paths, key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            source = Scenario.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if source.scenario_id != target.scenario_id and _same_location(source, target):
            yield source


def save_artifact_snapshot(scenario: Scenario, directory: Path) -> None:
    """Preserve reusable output metadata independently of deletable chat records.

    No conversation, AI responses, supervisor reasoning, jobs or UI messages
    enter this cache. Large datasets remain in their original artifact files.
    """
    if not enabled():
        return
    kinds = {"synthetic_population", "weekly_mobility", "frontier_csv", "candidate_map", "site_demand",
             "route_plan", "vaccination_behavior_model", "abm_uptake_request", "uptake_simulation", "infection_comparison"}
    artifacts = {key: artifact for key, artifact in scenario.artifacts.items()
                 if artifact.kind in kinds and _paths_exist(artifact)}
    artifacts = {key: artifact.model_copy(deep=True) for key, artifact in artifacts.items()}
    for artifact in artifacts.values():
        if artifact.kind == "synthetic_population":
            artifact.paths.pop("map", None)
            artifact.summary.pop("view_signature", None)
    if not artifacts:
        return
    snapshot = Scenario(
        request=scenario.request.model_copy(deep=True), artifacts=artifacts,
        candidates={key: candidate for key, candidate in scenario.candidates.items() if candidate.artifact_id in artifacts},
        selected_candidate_id=scenario.selected_candidate_id,
        routes={key: route for key, route in scenario.routes.items() if route.artifact_id in artifacts},
        behavior_models={key: model for key, model in scenario.behavior_models.items() if model.artifact_id in artifacts},
        simulations={key: simulation for key, simulation in scenario.simulations.items() if simulation.artifact_id in artifacts},
    )
    identity = json.dumps(snapshot.model_dump(mode="json", include={
        "request", "artifacts", "candidates", "selected_candidate_id", "routes", "behavior_models", "simulations",
    }), sort_keys=True)
    snapshot.scenario_id = "cache_" + hashlib.sha256(identity.encode()).hexdigest()[:24]
    root = directory / ".artifact_cache"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{snapshot.scenario_id}.json"
    if not path.exists():
        path.write_text(snapshot.model_dump_json(indent=2), encoding="utf-8")


def _cached_artifact(source: Artifact, *, input_artifact_ids: list[str] | None = None) -> Artifact:
    summary = dict(source.summary)
    summary["demo_cache"] = "reused from a completed saved scenario"
    return Artifact(
        kind=source.kind, producer="DemoCache", paths=dict(source.paths), summary=summary,
        input_artifact_ids=input_artifact_ids if input_artifact_ids is not None else [],
        provenance=[*source.provenance, {"cache": "VAXIM_DEMO_CACHE"}], seed=source.seed,
    )


def triangle_cache_key(request: "TriangleRequest") -> dict[str, object]:
    """The complete set of placement choices that must match for reuse."""

    return {
        "schema": 1,
        "k_min": request.k_min,
        "k_max": request.k_max,
        "routine_coverage_target": request.routine_coverage_target,
        "mua_coverage_target": request.mua_coverage_target,
        "time_limit_seconds": request.time_limit_seconds,
        "depot_policy": request.depot_policy,
    }


def record_triangle_cache_key(scenario: Scenario, candidates: list[PlacementCandidate], request: "TriangleRequest") -> None:
    """Attach a verified planning key to freshly generated frontier output."""

    frontier_id = next((candidate.artifact_id for candidate in candidates if candidate.artifact_id), None)
    if frontier_id is not None and frontier_id in scenario.artifacts:
        scenario.artifacts[frontier_id].summary["demo_cache_key"] = triangle_cache_key(request)
        scenario.touch()


def reuse_population(scenario: Scenario, store: ScenarioStore) -> Artifact | None:
    """Reuse exact-geography population data and render a fresh map view."""

    current = next((item for item in reversed(list(scenario.artifacts.values()))
                    if _compatible_population(item, scenario)), None)
    if current is not None:
        refresh_population_view(current, scenario, force=True)
        return current
    for source in _sources(store, scenario) or ():
        artifact = next((item for item in reversed(list(source.artifacts.values()))
                         if _compatible_population(item, scenario)), None)
        if artifact is not None:
            copied = _cached_artifact(artifact)
            refresh_population_view(copied, scenario, force=True)
            return scenario.add_artifact(copied)
    return None


def refresh_population_view(artifact: Artifact, scenario: Scenario, *, force: bool = False) -> None:
    """Render current presentation from cached population/points, never cached HTML."""
    from vaxim.visualization.population_map import render_population_map, population_view_signature, _point_data_path
    if not artifact.paths.get("csv") or not Path(artifact.paths["csv"]).is_file():
        return
    population = Path(artifact.paths["csv"])
    label = (scenario.request.city or "") + (" city" if scenario.request.geography_scope == "city" else "")
    signature = population_view_signature(population, label)
    if (not force and artifact.summary.get("view_signature") == signature
            and artifact.paths.get("map") and Path(artifact.paths["map"]).is_file()):
        return
    destination = population.parent / "views" / scenario.scenario_id / f"{population.stem}_{artifact.id[:8]}.html"
    render_population_map(population, destination, study_name=label)
    artifact.paths["map"] = str(destination.resolve())
    artifact.paths["points"] = str(_point_data_path(population).resolve())
    artifact.summary["map_study_name"] = label
    artifact.summary["view_signature"] = signature


def reuse_local_population(scenario: Scenario, data_dir: str = "data") -> Artifact | None:
    """Recover legacy CLI outputs with an exact geographic cache identity."""
    # Older CLI runs may have complete outputs but no surviving scenario JSON.
    # Require an exact canonical place/state key and matching geographic metadata;
    # never substitute a namesake county for an explicitly requested city.
    if not enabled():
        return None
    place, state = scenario.request.city or "", scenario.request.state or ""
    key = re.sub(r"[^\w]+", "_", f"{place}_{state}").strip("_")
    root = Path(data_dir)
    population = root / f"{key}_synthetic_population.csv"
    boundary = root / "web" / "osm" / f"{key}_boundary.json"
    if not all(path.is_file() for path in (population, boundary)):
        return None
    try:
        records = json.loads(boundary.read_text(encoding="utf-8"))
        scope = scenario.request.geography_scope or ("county" if place.lower().endswith(" county") else "city")
        matched = next((item for item in records if item.get("name", "").casefold() == place.casefold()
                        and item.get("addresstype") == scope and item.get("geojson")), None)
        if matched is None:
            return None
        with population.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream))
        if row.get("state", "").upper() != state.upper() or not {"home_latitude", "home_longitude"} <= row.keys():
            return None
    except (OSError, ValueError, TypeError, StopIteration):
        return None
    artifact = Artifact(
        kind="synthetic_population", producer="DemoCache",
        paths={"csv": str(population.resolve()), "data_web": str((root / "web").resolve())},
        summary={"county": place, "state": state, "geography_scope": scope,
                 "demo_cache": "reused existing CLI output with matching geographic metadata",
                 "boundary_osm_id": matched.get("osm_id")},
        provenance=[{"cache": "VAXIM_DEMO_CACHE", "boundary": str(boundary.resolve())}],
    )
    refresh_population_view(artifact, scenario, force=True)
    return scenario.add_artifact(artifact)


def reuse_triangle(scenario: Scenario, store: ScenarioStore, request: "TriangleRequest") -> list[PlacementCandidate] | None:
    """Register a complete cached frontier, map, demands, and mobility inputs."""

    for source in _sources(store, scenario) or ():
        population = next((item for item in reversed(list(source.artifacts.values()))
                           if item.kind == "synthetic_population" and _paths_exist(item)), None)
        if population is not None and file_digest(population.paths["csv"]) != file_digest(request.population_csv):
            continue
        frontier = next((item for item in reversed(list(source.artifacts.values()))
                         if item.kind == "frontier_csv" and _paths_exist(item)), None)
        if (frontier is None or not source.candidates
                or frontier.summary.get("demo_cache_key") != triangle_cache_key(request)):
            continue
        map_artifact = next((item for item in reversed(list(source.artifacts.values()))
                             if item.kind == "candidate_map" and _paths_exist(item)), None)
        if map_artifact is None and any(item.kind == "candidate_map" for item in source.artifacts.values()):
            continue
        if any(candidate.demand_artifact_id and (
            candidate.demand_artifact_id not in source.artifacts
            or not _paths_exist(source.artifacts[candidate.demand_artifact_id])
        ) for candidate in source.candidates.values()):
            continue
        try:
            candidates = import_frontier_csv(
                scenario, frontier.paths["csv"], source="triangle",
                map_path=map_artifact.paths["html"] if map_artifact else None,
            )
        except (KeyError, OSError, ValueError):
            continue
        record_triangle_cache_key(scenario, candidates, request)
        for candidate in candidates:
            cached_candidate = source.candidates.get(candidate.id)
            if cached_candidate is None or not cached_candidate.demand_artifact_id:
                continue
            demand = source.artifacts.get(cached_candidate.demand_artifact_id)
            if demand is not None and _paths_exist(demand):
                artifact = scenario.add_artifact(_cached_artifact(demand, input_artifact_ids=[candidate.artifact_id] if candidate.artifact_id else []))
                candidate.demand_artifact_id = artifact.id
        mobility = next((item for item in reversed(list(source.artifacts.values()))
                         if item.kind == "weekly_mobility" and _paths_exist(item)), None)
        if mobility is not None:
            scenario.add_artifact(_cached_artifact(mobility))
        model = next((item for item in reversed(list(source.artifacts.values()))
                      if item.kind == "vaccination_behavior_model" and _paths_exist(item)), None)
        if model is not None:
            copied = scenario.add_artifact(_cached_artifact(model))
            behavior = BehaviorModelArtifact(artifact_id=copied.id, calibration_label="synthetic behavioral scenario")
            scenario.behavior_models[behavior.id] = behavior
        return candidates
    return None


def reuse_route(scenario: Scenario, store: ScenarioStore, candidate_id: str, *, van_count: int | None = None,
                horizon_days: int | None = None) -> Artifact | None:
    """Register a complete route map/schedule for the selected cached plan."""

    for source in _sources(store, scenario) or ():
        route = next((item for item in source.routes.values() if item.candidate_id == candidate_id), None)
        artifact = source.artifacts.get(route.artifact_id) if route is not None else None
        source_candidate = source.candidates.get(candidate_id)
        target_candidate = scenario.candidates.get(candidate_id)
        if (source_candidate is None or target_candidate is None
                or set(source_candidate.site_ids) != set(target_candidate.site_ids)):
            continue
        if source_candidate.demand_artifact_id and target_candidate.demand_artifact_id:
            source_demand = source.artifacts.get(source_candidate.demand_artifact_id)
            target_demand = scenario.artifacts.get(target_candidate.demand_artifact_id)
            if (source_demand is None or target_demand is None or not _paths_exist(source_demand)
                    or not _paths_exist(target_demand)
                    or file_digest(source_demand.paths["csv"]) != file_digest(target_demand.paths["csv"])):
                continue
        if artifact is not None and (
            (van_count is not None and artifact.summary.get("fleet") != van_count)
            or (horizon_days is not None and artifact.summary.get("horizon_days") != horizon_days)
        ):
            continue
        if artifact is not None and artifact.kind == "route_plan" and _paths_exist(artifact):
            if scenario.request.campaign_start_date:
                try:
                    saved = json.loads(Path(artifact.paths["json"]).read_text(encoding="utf-8"))
                    if saved.get("start_date") != scenario.request.campaign_start_date:
                        continue
                except (OSError, ValueError, KeyError):
                    continue
            copied = scenario.add_artifact(_cached_artifact(artifact))
            cached_route = RouteArtifact(candidate_id=candidate_id, artifact_id=copied.id, feasibility=route.feasibility)
            scenario.routes[cached_route.id] = cached_route
            scenario.touch()
            return copied
    return None
