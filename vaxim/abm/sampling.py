"""Deterministic representative sampling shared by ABM output tools."""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path


def representative_agent_ids(population_path: str | Path, sample_size: int, seed: int) -> set[str]:
    """Select IDs preserving tract, age, sex, and race/ethnicity proportions."""
    strata: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    with Path(population_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"agent_id", "tract_geoid", "age_group", "sex", "race_ethnicity"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{population_path} is missing representative-sampling columns: {', '.join(sorted(missing))}")
        for row in reader:
            agent_id = str(row.get("agent_id") or "").strip()
            if agent_id:
                strata[(row.get("tract_geoid") or "", row.get("age_group") or "", row.get("sex") or "", row.get("race_ethnicity") or "")].append(agent_id)
    population = sum(len(values) for values in strata.values())
    if not population:
        raise ValueError(f"No agent IDs found in {population_path}")
    target = min(population, max(1, sample_size))
    allocations = {key: 0 for key in strata}
    if target >= len(strata):
        for key in allocations:
            allocations[key] = 1
    remaining = target - sum(allocations.values())
    while remaining:
        eligible = [key for key, values in strata.items() if allocations[key] < len(values)]
        key = max(eligible, key=lambda item: (target * len(strata[item]) / population - allocations[item], len(strata[item]), item))
        allocations[key] += 1; remaining -= 1
    rng, selected = random.Random(seed), set()
    for key in sorted(strata):
        selected.update(rng.sample(strata[key], allocations[key]))
    return selected
