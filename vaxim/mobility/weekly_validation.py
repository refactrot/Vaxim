"""Compare assigned weekly person-days with weighted NHTS donor-day targets."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from .weekly_trip_assignment import ACTIVITY_CATEGORIES, DonorDay, load_nhts_donor_days

CATEGORIES = ("home",) + ACTIVITY_CATEGORIES


def _normalise(values: dict[str, float]) -> dict[str, float]:
    total = sum(values.values())
    return {key: value / total if total else 0.0 for key, value in values.items()}


def _bucket(trip_count: int) -> str:
    return "10+" if trip_count >= 10 else str(trip_count)


def _chain(donor: DonorDay) -> str:
    if not donor.legs:
        return "home"
    return "->".join((donor.legs[0].origin,) + tuple(leg.destination for leg in donor.legs))


def _weighted_nhts(pools: dict[tuple[str, str], list[DonorDay]]) -> dict:
    # Every donor appears once in its role pool and once in ``all``; use only
    # the latter to avoid double counting NHTS respondents.
    donors = [donor for (day_type, role), entries in pools.items() if role == "all" for donor in entries]
    destination = Counter(); trip_counts = Counter(); chains = Counter(); od = defaultdict(float)
    for donor in donors:
        trip_counts[_bucket(len(donor.legs))] += donor.weight
        chains[_chain(donor)] += donor.weight
        for leg in donor.legs:
            destination[leg.destination] += donor.weight
            od[f"{leg.origin}|{leg.destination}"] += donor.weight
    return {"destination": _normalise({category: destination[category] for category in CATEGORIES}), "trip_counts": _normalise({str(i): trip_counts[str(i)] for i in range(10)} | {"10+": trip_counts["10+"]}), "chains": _normalise(dict(chains)), "od": _normalise({f"{origin}|{destination}": od[f"{origin}|{destination}"] for origin in CATEGORIES for destination in CATEGORIES})}


def _simulation(chains_path: str | Path, legs_path: str | Path) -> dict:
    destination = Counter(); trip_counts = Counter(); chains = Counter(); od = defaultdict(float)
    with Path(chains_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            trip_counts[_bucket(int(row["trip_count"]))] += 1
            chains[row["complete_chain"]] += 1
    with Path(legs_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            destination[row["destination_category"]] += 1
            od[f"{row['origin_category']}|{row['destination_category']}"] += 1
    return {"destination": _normalise({category: destination[category] for category in CATEGORIES}), "trip_counts": _normalise({str(i): trip_counts[str(i)] for i in range(10)} | {"10+": trip_counts["10+"]}), "chains": _normalise(dict(chains)), "od": _normalise({f"{origin}|{destination}": od[f"{origin}|{destination}"] for origin in CATEGORIES for destination in CATEGORIES})}


def validate_weekly_assignment(chains_path: str | Path, legs_path: str | Path, person_path: str | Path, trip_path: str | Path, *, cbsa: str, output_path: str | Path, top_chains: int = 10) -> dict:
    target = _weighted_nhts(load_nhts_donor_days(person_path, trip_path, cbsa))
    simulation = _simulation(chains_path, legs_path)
    ranked = sorted(set(target["chains"]) | set(simulation["chains"]), key=lambda chain: max(target["chains"].get(chain, 0), simulation["chains"].get(chain, 0)), reverse=True)[:top_chains]
    payload = {"categories": list(CATEGORIES), "trip_count_bins": [str(i) for i in range(10)] + ["10+"], "top_chains": ranked, "weighted_nhts": target, "simulation": simulation, "od_residual": {key: simulation["od"][key] - target["od"][key] for key in target["od"]}}
    Path(output_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Create weighted-NHTS versus weekly-assignment validation data.")
    parser.add_argument("--chains", required=True); parser.add_argument("--legs", required=True)
    parser.add_argument("--nhts-persons", required=True); parser.add_argument("--nhts-trips", required=True); parser.add_argument("--cbsa", required=True); parser.add_argument("--output", required=True)
    args = parser.parse_args()
    validate_weekly_assignment(args.chains, args.legs, args.nhts_persons, args.nhts_trips, cbsa=args.cbsa, output_path=args.output)
    print(f"Wrote validation data to {args.output}")


if __name__ == "__main__":
    main()
