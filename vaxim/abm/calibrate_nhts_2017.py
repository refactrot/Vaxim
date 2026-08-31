"""Fit Vaxim's need-based scheduler to weighted national 2017 NHTS weekdays.

The calibration deliberately lives with the Vaxim ABM rather than importing an
ASSIP configuration.  It compares the scheduler's generated activity shares,
origin-destination flows, trip counts, and complete daily chains to all adult
weekday records in the NHTS public-use person and trip tables.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from typing import Iterable

from .model import NeedScheduler
from .runner import DEFAULT_CONFIG, load_config, read_agents


NHTS_PURPOSES = {
    1: "home", 2: "home", 3: "workplace", 4: "workplace", 8: "schools",
    13: "restaurants", 15: "recreation", 16: "recreation", 17: "recreation",
    19: "recreation", 5: "errands", 6: "errands", 7: "errands", 9: "errands",
    10: "errands", 11: "errands", 12: "errands", 14: "errands", 18: "errands",
    97: "errands",
}
WEEKDAYS = {2, 3, 4, 5, 6}
RATE_GRID = {
    "restaurants": (0.008, 0.012),
    "recreation": (0.012, 0.018),
    "errands": (0.028, 0.040),
}
BEHAVIOR_GRID = {
    "stay_home_probability": (0.02, 0.06),
    "flexible_return_home_probability": (0.15, 0.30),
    "flexible_activity_day_probability": (0.65, 0.80),
    "mandatory_return_home_probability": (0.15, 0.30),
    "work_attendance_probability": (0.75, 0.90),
    "school_participation_probability": (0.08, 0.16),
}


def _number(value: object, default: float = 0.0) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return default


def _integer(value: object) -> int | None:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def _normalized(values: Counter) -> dict[str, float]:
    total = sum(values.values())
    return {str(key): value / total for key, value in values.items()} if total else {}


def _similarity(left: dict[str, float], right: dict[str, float]) -> float:
    """Return the bounded similarity used by the existing validation reports."""
    keys = set(left) | set(right)
    return max(0.0, 1 - (sum((left.get(key, 0) - right.get(key, 0)) ** 2 for key in keys) ** 0.5) / 2**0.5)


def _overlap(left: dict[str, float], right: dict[str, float]) -> float:
    return sum(min(left.get(key, 0), right.get(key, 0)) for key in set(left) | set(right))


def _matches_cbsa(value: object, cbsa: str) -> bool:
    text = str(value or "").strip()
    return text == cbsa or text.split(".", 1)[0].zfill(5) == cbsa


def nhts_patterns(person_path: str | Path, trip_path: str | Path, *, cbsa: str | None = None) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    """Read weighted adult weekday patterns from the 2017 NHTS release.

    ``cbsa=None`` uses the entire nationally representative public-use sample;
    a code selects the corresponding NHTS CBSA pool, including ``XXXXX``.
    """
    people: dict[tuple[str, str], float] = {}
    with Path(person_path).open(newline="", encoding="latin-1") as handle:
        for row in csv.DictReader(handle):
            if (_integer(row.get("TRAVDAY")) not in WEEKDAYS or _number(row.get("R_AGE"), -1) < 18
                    or (cbsa is not None and not _matches_cbsa(row.get("HH_CBSA"), cbsa))):
                continue
            key = (row.get("HOUSEID", ""), row.get("PERSONID", ""))
            if all(key):
                people[key] = max(0.0, _number(row.get("WTPERFIN"), 1.0))
    activity, flow = Counter(), Counter()
    trip_counts = Counter({key: 0 for key in people})
    chains: dict[tuple[str, str], list[tuple[int, str, str]]] = defaultdict(list)
    rows_seen = rows_kept = 0
    with Path(trip_path).open(newline="", encoding="latin-1") as handle:
        for row in csv.DictReader(handle):
            rows_seen += 1
            key = (row.get("HOUSEID", ""), row.get("PERSONID", ""))
            if (key not in people or _integer(row.get("TRAVDAY")) not in WEEKDAYS
                    or (cbsa is not None and not _matches_cbsa(row.get("HH_CBSA"), cbsa))):
                continue
            origin, destination = NHTS_PURPOSES.get(_integer(row.get("WHYFROM"))), NHTS_PURPOSES.get(_integer(row.get("WHYTO")))
            if origin is None or destination is None:
                continue
            weight = max(0.0, _number(row.get("WTTRDFIN"), 1.0))
            activity[destination] += weight
            flow[f"{origin}->{destination}"] += weight
            trip_counts[key] += 1
            chains[key].append((_integer(row.get("TDTRPNUM")) or 0, origin, destination))
            rows_kept += 1
    count_distribution, chain_distribution = Counter(), Counter()
    for key, weight in people.items():
        count_distribution[trip_counts[key]] += weight
        diary = sorted(chains[key])
        chain = ("home",) if not diary else tuple([diary[0][1], *[item[2] for item in diary]])
        chain_distribution["->".join(chain)] += weight
    return {
        "activity": _normalized(activity), "flow": _normalized(flow),
        "trip_count": _normalized(count_distribution), "chains": _normalized(chain_distribution),
    }, {"eligible_adult_weekday_person_days": len(people), "trip_rows_seen": rows_seen, "trip_rows_kept": rows_kept}


def simulated_patterns(agents, buildings, config: dict, days: int) -> dict[str, dict[str, float]]:
    agents = copy.deepcopy(agents)
    scheduler = NeedScheduler(buildings, config, int(config["seed"]))
    activity, flow, trip_counts, chains = Counter(), Counter(), Counter(), Counter()
    for day in range(days):
        for agent in agents:
            legs = scheduler.build_day(agent, day)
            trip_counts[len(legs)] += 1
            chains["->".join(["home", *[leg.destination_kind for leg in legs]])] += 1
            for leg in legs:
                activity[leg.destination_kind] += 1
                flow[f"{leg.origin_kind}->{leg.destination_kind}"] += 1
    return {"activity": _normalized(activity), "flow": _normalized(flow), "trip_count": _normalized(trip_counts), "chains": _normalized(chains)}


def _trials() -> Iterable[dict]:
    rate_values = product(*(RATE_GRID[name] for name in ("restaurants", "recreation", "errands")))
    behavior_names = tuple(BEHAVIOR_GRID)
    behavior_values = tuple(product(*(BEHAVIOR_GRID[name] for name in behavior_names)))
    for rates in rate_values:
        for values in behavior_values:
            yield {"need_rates_per_hour": dict(zip(("restaurants", "recreation", "errands"), rates)), **dict(zip(behavior_names, values)), "retain_excess_need": True}


def calibrate(*, population: str | Path, pois: str | Path, person_path: str | Path, trip_path: str | Path, output: str | Path, cbsa: str | None = None, population_limit: int = 500, days: int = 14) -> dict:
    empirical, source = nhts_patterns(person_path, trip_path, cbsa=cbsa)
    if not source["eligible_adult_weekday_person_days"]:
        if cbsa == "XXXXX":
            raise ValueError("No adult weekday NHTS records found in the national fallback pool")
        print(f"No adult weekday NHTS records found for CBSA {cbsa}; using the national NHTS fallback pool (XXXXX).", flush=True)
        empirical, source = nhts_patterns(person_path, trip_path, cbsa="XXXXX")
        source_cbsa = "XXXXX"
    else:
        source_cbsa = cbsa
    base_config = load_config(DEFAULT_CONFIG)
    agents, buildings = read_agents(population, pois, base_config, population_limit=population_limit)
    total_trials = len(tuple(_trials()))
    results = []
    for number, parameters in enumerate(_trials(), 1):
        config = copy.deepcopy(base_config)
        config.update(parameters)
        simulation = simulated_patterns(agents, buildings, config, days)
        scores = {name: _similarity(simulation[name], empirical[name]) for name in ("activity", "flow", "trip_count")}
        chain_overlap = _overlap(simulation["chains"], empirical["chains"])
        maximum_activity_error = max(abs(simulation["activity"].get(category, 0) - empirical["activity"].get(category, 0)) for category in ("home", "workplace", "schools", "restaurants", "recreation", "errands"))
        objective = .25 * scores["activity"] + .10 * scores["flow"] + .35 * scores["trip_count"] + .25 * chain_overlap + .05 * (1 - maximum_activity_error)
        results.append({"parameters": parameters, "scores": scores, "chain_distribution_overlap": chain_overlap, "maximum_activity_share_error": maximum_activity_error, "calibration_objective": objective})
        if number % 32 == 0:
            print(f"National NHTS calibration: {number}/{total_trials} trials", flush=True)
    results.sort(key=lambda item: item["calibration_objective"], reverse=True)
    report = {"reference": {"survey": "2017 NHTS national public-use release", "requested_cbsa": cbsa, "source_cbsa": source_cbsa, "travel_days": sorted(WEEKDAYS), "population": "adults age 18+", **source}, "simulation": {"population_csv": str(population), "poi_csv": str(pois), "agents": len(agents), "days": days, "seed": base_config["seed"]}, "objective_weights": {"activity_similarity": .25, "flow_similarity": .10, "trip_count_similarity": .35, "complete_chain_overlap": .25, "maximum_activity_error": .05}, "best": results[0], "trials": results}
    destination = Path(output); destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate Vaxim's need scheduler to nationally representative 2017 NHTS weekdays.")
    parser.add_argument("population"); parser.add_argument("pois")
    parser.add_argument("--nhts-persons", default="data/web/nhts/2017/National_DC/perpub.csv")
    parser.add_argument("--nhts-trips", default="data/web/nhts/2017/National_DC/trippub.csv")
    parser.add_argument("--cbsa", help="NHTS CBSA code; omit for the full national sample")
    parser.add_argument("--output", default="output/calibration/national_nhts_2017_need_scheduler.json")
    parser.add_argument("--population-limit", type=int, default=500); parser.add_argument("--days", type=int, default=14)
    args = parser.parse_args()
    report = calibrate(population=args.population, pois=args.pois, person_path=args.nhts_persons, trip_path=args.nhts_trips, output=args.output, cbsa=args.cbsa, population_limit=args.population_limit, days=args.days)
    print(json.dumps(report["best"], indent=2))


if __name__ == "__main__":
    main()
