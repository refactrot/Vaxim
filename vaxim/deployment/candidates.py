"""Normalize CSV frontier output into user-selectable candidate records."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from .scenario import Artifact, PlacementCandidate, Scenario


_METRIC_FIELDS = (
    "budget", "fleet_cap", "radius_km", "mobile_van_count", "covered_clients",
    "target_clients", "total_clients", "coverage_target", "desert_coverage_target",
    "desert_covered_clients", "desert_total_clients", "routine_van_count",
    "mua_van_count", "solver_status", "infeasibility_reason", "profile_id",
)


def import_frontier_csv(
    scenario: Scenario,
    path: str | Path,
    *,
    source: str,
    map_path: str | Path | None = None,
) -> list[PlacementCandidate]:
    """Import a routine, triangle, or split-fleet CSV without ranking it."""

    source_path = Path(path)
    with source_path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Frontier CSV contains no rows: {source_path}")
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        candidate_id = (row.get("solution_id") or "").strip()
        if candidate_id:
            groups[candidate_id].append(row)
    if not groups:
        raise ValueError(f"Frontier CSV has no solution_id values: {source_path}")
    artifact = scenario.add_artifact(Artifact(kind="frontier_csv", producer="OptimizationAgent", paths={"csv": str(source_path.resolve())}))
    map_artifact = None
    if map_path is not None:
        map_artifact = scenario.add_artifact(Artifact(kind="candidate_map", producer="OptimizationAgent", paths={"html": str(Path(map_path).resolve())}, input_artifact_ids=[artifact.id]))
    candidates: list[PlacementCandidate] = []
    for candidate_id, group in sorted(groups.items()):
        first = group[0]
        sites = sorted({(row.get("site_id") or "").strip() for row in group if (row.get("site_id") or "").strip()})
        metrics = {name: first[name] for name in _METRIC_FIELDS if first.get(name, "") != ""}
        candidate = PlacementCandidate(
            id=candidate_id, source=source, title=first.get("profile_id") or candidate_id,
            site_ids=sites, metrics=metrics, artifact_id=artifact.id,
            map_artifact_id=map_artifact.id if map_artifact else None,
        )
        scenario.add_candidate(candidate)
        candidates.append(candidate)
    return candidates


def candidate_table(scenario: Scenario) -> str:
    """Render a neutral, compact terminal summary of every selectable plan."""

    if not scenario.candidates:
        return "No candidates are available. Ask the master to generate or import a frontier."
    lines = ["ID | source | sites | fleet | radius | status"]
    for candidate in scenario.candidates.values():
        metrics = candidate.metrics
        fleet = metrics.get("fleet_cap", metrics.get("budget", metrics.get("mobile_van_count", "")))
        lines.append(" | ".join((candidate.id, candidate.source, str(len(candidate.site_ids)), str(fleet), str(metrics.get("radius_km", "")), str(metrics.get("solver_status", "")))))
    return "\n".join(lines)
