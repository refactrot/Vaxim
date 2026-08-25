"""Allocate one mobile-van fleet between routine mobility and MUA access."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from vaxim.deployment.demand_estimation import estimate_mobile_van_demand
from vaxim.deployment.mua_optimizer import optimize_mua_frontier
from vaxim.deployment.optimizer import DEFAULT_MIN_VAN_SEPARATION_KM, OptimizationError, run_optimizer
from vaxim.deployment.visualizations import generate_split_fleet_slider_map
from vaxim.preprocessing.data_downloader import DatasetDownloader


def split_fleet_budget(total_van_budget: int, mua_van_fraction: float) -> tuple[int, int]:
    """Return ``(routine_vans, mua_vans)`` from one total fleet budget."""
    if total_van_budget < 1:
        raise ValueError("total_van_budget must be at least 1")
    if not 0 < mua_van_fraction < 1:
        raise ValueError("mua_van_fraction must be strictly between 0 and 1")
    if total_van_budget == 1:
        return (0, 1) if mua_van_fraction >= .5 else (1, 0)
    mua_vans = max(1, min(total_van_budget - 1, round(total_van_budget * mua_van_fraction)))
    return total_van_budget - mua_vans, mua_vans


def optimize_split_fleet(*, county: str, state: str, trip_legs_csv: str | Path, poi_csv: str | Path, population_csv: str | Path, output_dir: str | Path, total_van_budget: int, mua_van_fraction: float = 1 / 3, routine_coverage_target: float = .95, mua_coverage_target: float = .95, data_dir: str | Path = "data", time_limit_seconds: int | None = 30, max_distance_pairs: int = 10_000_000, enable_clustering: bool = False, min_van_separation_km: float = DEFAULT_MIN_VAN_SEPARATION_KM, mua_infeasibility_policy: str = "underfill") -> dict[str, Path]:
    """Run one routine deployment plus one dedicated MUA deployment."""
    routine_vans, mua_vans = split_fleet_budget(total_van_budget, mua_van_fraction)
    if mua_infeasibility_policy not in {"underfill", "strict"}:
        raise ValueError("mua_infeasibility_policy must be 'underfill' or 'strict'")
    destination = Path(output_dir); destination.mkdir(parents=True, exist_ok=True)
    routine_csv = destination / "routine_van_solution.csv"
    mua_csv = destination / "mua_van_solution.csv"
    print(f"Total fleet: {total_van_budget} vans -> {routine_vans} routine + {mua_vans} MUA-reserved.")
    if routine_vans:
        run_optimizer(county=county, state=state, trip_legs_csv=trip_legs_csv, poi_csv=poi_csv, output_csv=routine_csv, data_dir=data_dir, k_min=routine_vans, k_max=routine_vans, coverage_target=routine_coverage_target, time_limit_seconds=time_limit_seconds, max_distance_pairs=max_distance_pairs, enable_clustering=enable_clustering, min_van_separation_km=min_van_separation_km)
    else:
        routine_csv.write_text("allocation_status\nnot allocated for this total-budget split\n", encoding="utf-8")
    if mua_vans:
        optimize_mua_frontier(county=county, state=state, population_csv=population_csv, output_csv=mua_csv, k_min=mua_vans, k_max=mua_vans, coverage_target=mua_coverage_target, data_dir=data_dir, time_limit_seconds=time_limit_seconds, min_van_separation_km=min_van_separation_km, allow_underfilled=mua_infeasibility_policy == "underfill")
    else:
        mua_csv.write_text("allocation_status\nnot allocated for this total-budget split\n", encoding="utf-8")
    demand_csv = destination / "site_demand_estimates.csv"
    sampled_population = Path(trip_legs_csv).with_name("weekly_assignment_population_sample.csv")
    demand_status = "UNAVAILABLE"
    if sampled_population.is_file():
        estimate_mobile_van_demand(
            trip_legs_csv=trip_legs_csv,
            poi_csv=poi_csv,
            sampled_population_csv=sampled_population,
            routine_solution_csv=routine_csv,
            mua_solution_csv=mua_csv,
            output_csv=demand_csv,
        )
        demand_status = "MODELED_UNCALIBRATED"
    else:
        print(f"Skipping site demand estimates: sampled population file not found at {sampled_population}.")
    summary = destination / "fleet_allocation.json"
    mua_result: dict[str, str] = {}
    if mua_vans:
        with mua_csv.open(newline="", encoding="utf-8-sig") as handle:
            mua_result = next(csv.DictReader(handle), {})
    summary.write_text(json.dumps({"total_van_budget": total_van_budget, "mua_van_fraction": mua_van_fraction, "routine_van_budget": routine_vans, "mua_van_budget": mua_vans, "routine_coverage_target": routine_coverage_target, "mua_home_coverage_target": mua_coverage_target, "min_van_separation_km": min_van_separation_km, "mua_infeasibility_policy": mua_infeasibility_policy, "mua_allocation_status": mua_result.get("allocation_status", "NOT_ALLOCATED"), "mua_requested_van_count": int(mua_result.get("requested_mobile_van_count") or 0), "mua_placed_van_count": int(mua_result.get("mobile_van_count") or 0), "mua_infeasibility_reason": mua_result.get("infeasibility_reason", ""), "demand_estimation_status": demand_status, "site_demand_estimates_csv": demand_csv.name if demand_status != "UNAVAILABLE" else "", "routine_solution_csv": routine_csv.name, "mua_solution_csv": mua_csv.name}, indent=2), encoding="utf-8")
    return {"routine": routine_csv, "mua": mua_csv, "allocation": summary}


def optimize_split_fleet_frontier(*, k_min: int, k_max: int, **kwargs: object) -> dict[int, dict[str, Path]]:
    """Run the fixed-ratio split for every inclusive total-fleet budget."""
    if k_min < 1 or k_max < k_min:
        raise ValueError("Require 1 <= k_min <= k_max for a split fleet")
    output_root = Path(str(kwargs.pop("output_dir")))
    results: dict[int, dict[str, Path]] = {}
    for total_budget in range(k_min, k_max + 1):
        results[total_budget] = optimize_split_fleet(
            **kwargs, output_dir=output_root / f"total_k{total_budget}", total_van_budget=total_budget
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Split one van fleet between routine-trip and MUA home-access optimization.")
    parser.add_argument("--county", required=True); parser.add_argument("--state", required=True)
    parser.add_argument("--trip-legs", required=True); parser.add_argument("--pois", required=True); parser.add_argument("--population", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--k-min", type=int, required=True, help="minimum total fleet budget (at least 1)"); parser.add_argument("--k-max", type=int, required=True, help="maximum total fleet budget")
    parser.add_argument("--mua-van-fraction", type=float, default=1 / 3)
    parser.add_argument("--routine-coverage-target", type=float, default=.95); parser.add_argument("--mua-coverage-target", type=float, default=.95)
    parser.add_argument("--data-dir", default="data"); parser.add_argument("--time-limit-seconds", type=int, default=30); parser.add_argument("--max-distance-pairs", type=int, default=10_000_000); parser.add_argument("--enable-clustering", action="store_true")
    parser.add_argument("--min-van-separation-km", type=float, default=DEFAULT_MIN_VAN_SEPARATION_KM, help="minimum distance between routine vans and between MUA vans; set 0 to disable")
    parser.add_argument("--mua-infeasibility-policy", choices=("underfill", "strict"), default="underfill", help="underfill deploys the maximum feasible MUA sites; strict stops on an MUA shortfall")
    args = parser.parse_args()
    paths = optimize_split_fleet_frontier(k_min=args.k_min, k_max=args.k_max, county=args.county, state=args.state, trip_legs_csv=args.trip_legs, poi_csv=args.pois, population_csv=args.population, output_dir=args.output_dir, mua_van_fraction=args.mua_van_fraction, routine_coverage_target=args.routine_coverage_target, mua_coverage_target=args.mua_coverage_target, data_dir=args.data_dir, time_limit_seconds=args.time_limit_seconds, max_distance_pairs=args.max_distance_pairs, enable_clustering=args.enable_clustering, min_van_separation_km=args.min_van_separation_km, mua_infeasibility_policy=args.mua_infeasibility_policy)
    for total_budget, files in paths.items(): print(f"total_k{total_budget}: {files['allocation']}")
    county_key = DatasetDownloader._safe_name(f"{args.county}_{args.state}")
    cached_data = Path(args.data_dir) / "web"
    map_path = generate_split_fleet_slider_map(
        args.output_dir,
        cached_data / "osm" / f"{county_key}_healthcare_locations.csv",
        mua_geojson=cached_data / "hrsa" / f"{county_key}_mua.geojson",
        county_boundary_json=cached_data / "osm" / f"{county_key}_boundary.json",
        budgets=range(args.k_min, args.k_max + 1),
    )
    print(f"Interactive split-fleet map: {map_path}")


if __name__ == "__main__":
    main()
