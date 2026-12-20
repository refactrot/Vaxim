"""Allocate one mobile-van fleet between routine mobility and MUA access."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from vaxim.deployment.demand_estimation import estimate_mobile_van_demand
from vaxim.deployment.mua_optimizer import NoAdditionalMuaPlacementNeeded, optimize_mua_frontier
from vaxim.deployment.optimizer import DEFAULT_MIN_VAN_SEPARATION_KM, EPSILON_TRIANGLE_PROFILES, EpsilonTriangleProfile, MobileVaccinationOptimizer, OptimizationError, prepare_mobile_van_optimizer, run_optimizer
from vaxim.deployment.visualizations import generate_epsilon_triangle_map, generate_split_fleet_slider_map, generate_split_triangle_tradeoff_plots
from vaxim.preprocessing.data_downloader import DatasetDownloader


def split_fleet_budget(total_van_budget: int, mua_van_fraction: float) -> tuple[int, int]:
    """Return ``(routine_vans, mua_vans)`` from one total fleet budget."""
    if total_van_budget < 1:
        raise ValueError("total_van_budget must be at least 1")
    if not 0 <= mua_van_fraction <= 1:
        raise ValueError("mua_van_fraction must be in [0, 1]")
    if mua_van_fraction == 0:
        return total_van_budget, 0
    if mua_van_fraction == 1:
        return 0, total_van_budget
    if total_van_budget == 1:
        return (0, 1) if mua_van_fraction >= .5 else (1, 0)
    mua_vans = max(1, min(total_van_budget - 1, round(total_van_budget * mua_van_fraction)))
    return total_van_budget - mua_vans, mua_vans


def _write_no_incremental_mua_solution(
    output_csv: Path, *, requested_vans: int, total_residents: int, service_km: float,
) -> None:
    """Record an intentional zero-van MUA allocation for split-fleet outputs."""

    fields = (
        "solution_id", "budget", "requested_mobile_van_count", "mobile_van_count",
        "allocation_status", "infeasibility_reason", "radius_km", "mua_covered_residents",
        "mua_target_residents", "mua_total_residents", "mua_existing_healthcare_served_residents",
        "mua_residual_residents", "solver_status", "site_id", "longitude", "latitude",
    )
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow({
            "solution_id": f"mua_k{requested_vans}_no_incremental_need",
            "budget": requested_vans,
            "requested_mobile_van_count": requested_vans,
            "mobile_van_count": 0,
            "allocation_status": "NO_INCREMENTAL_MUA_NEED",
            "infeasibility_reason": "ALL_MUA_RESIDENTS_WITHIN_EXISTING_HEALTHCARE_SERVICE",
            "radius_km": service_km,
            "mua_covered_residents": total_residents,
            "mua_target_residents": total_residents,
            "mua_total_residents": total_residents,
            "mua_existing_healthcare_served_residents": total_residents,
            "mua_residual_residents": 0,
            "solver_status": "EXISTING_HEALTHCARE_SUFFICIENT",
            "site_id": "", "longitude": "", "latitude": "",
        })


def optimize_split_fleet(*, county: str, state: str, trip_legs_csv: str | Path, poi_csv: str | Path, population_csv: str | Path, output_dir: str | Path, total_van_budget: int, mua_van_fraction: float = 1 / 3, routine_coverage_target: float = .95, mua_coverage_target: float = .95, data_dir: str | Path = "data", time_limit_seconds: int | None = 30, max_distance_pairs: int = 10_000_000, enable_clustering: bool = False, min_van_separation_km: float = DEFAULT_MIN_VAN_SEPARATION_KM, mua_infeasibility_policy: str = "underfill", prepared_routine_optimizer: MobileVaccinationOptimizer | None = None, prepared_parking_csv: str | Path | None = None, prepared_healthcare_csv: str | Path | None = None, routine_cache: dict[int, Path] | None = None, mua_cache: dict[int, Path] | None = None) -> dict[str, Path]:
    """Run one routine deployment plus one dedicated MUA deployment."""
    routine_vans, mua_vans = split_fleet_budget(total_van_budget, mua_van_fraction)
    initially_allocated_routine_vans = routine_vans
    if mua_infeasibility_policy not in {"underfill", "strict"}:
        raise ValueError("mua_infeasibility_policy must be 'underfill' or 'strict'")
    destination = Path(output_dir); destination.mkdir(parents=True, exist_ok=True)
    routine_csv = destination / "routine_van_solution.csv"
    mua_csv = destination / "mua_van_solution.csv"
    print(f"Total fleet: {total_van_budget} vans -> {routine_vans} routine + {mua_vans} MUA-reserved.")
    if routine_vans:
        cached_routine = routine_cache.get(routine_vans) if routine_cache is not None else None
        if cached_routine is not None:
            print(f"Reusing exact routine solution for k={routine_vans}.")
            shutil.copyfile(cached_routine, routine_csv)
        else:
            run_optimizer(county=county, state=state, trip_legs_csv=trip_legs_csv, poi_csv=poi_csv, output_csv=routine_csv, data_dir=data_dir, k_min=routine_vans, k_max=routine_vans, coverage_target=routine_coverage_target, time_limit_seconds=time_limit_seconds, max_distance_pairs=max_distance_pairs, enable_clustering=enable_clustering, min_van_separation_km=min_van_separation_km, prepared_optimizer=prepared_routine_optimizer, parking_csv=prepared_parking_csv, healthcare_csv=prepared_healthcare_csv)
            if routine_cache is not None:
                routine_cache[routine_vans] = routine_csv
    else:
        routine_csv.write_text("allocation_status\nnot allocated for this total-budget split\n", encoding="utf-8")
    mua_reassigned_to_routine = 0
    mua_no_incremental_need = False
    if mua_vans:
        cached_mua = mua_cache.get(mua_vans) if mua_cache is not None else None
        if cached_mua is not None:
            print(f"Reusing exact MUA solution for k={mua_vans}.")
            shutil.copyfile(cached_mua, mua_csv)
            with mua_csv.open(newline="", encoding="utf-8-sig") as handle:
                mua_no_incremental_need = next(csv.DictReader(handle), {}).get("allocation_status") == "NO_INCREMENTAL_MUA_NEED"
        else:
            try:
                optimize_mua_frontier(county=county, state=state, population_csv=population_csv, output_csv=mua_csv, k_min=mua_vans, k_max=mua_vans, coverage_target=mua_coverage_target, data_dir=data_dir, time_limit_seconds=time_limit_seconds, min_van_separation_km=min_van_separation_km, allow_underfilled=mua_infeasibility_policy == "underfill")
            except NoAdditionalMuaPlacementNeeded as exc:
                _write_no_incremental_mua_solution(
                    mua_csv, requested_vans=mua_vans, total_residents=exc.total_residents,
                    service_km=exc.service_km,
                )
                mua_no_incremental_need = True
                if mua_cache is not None:
                    mua_cache[mua_vans] = mua_csv
            else:
                if mua_cache is not None:
                    mua_cache[mua_vans] = mua_csv
    else:
        mua_csv.write_text("allocation_status\nnot allocated for this total-budget split\n", encoding="utf-8")
    if mua_no_incremental_need:
        mua_reassigned_to_routine = mua_vans
        routine_vans = total_van_budget
        print(
            f"MUA access need is already met by existing healthcare; reassigning "
            f"{mua_vans} MUA-reserved van(s) to routine access (k={routine_vans})."
        )
        # The initial routine output may be cached under its smaller split
        # budget, but this path is about to be replaced by the full-fleet plan.
        if routine_cache is not None and routine_cache.get(initially_allocated_routine_vans) == routine_csv:
            routine_cache.pop(initially_allocated_routine_vans)
        cached_routine = routine_cache.get(routine_vans) if routine_cache is not None else None
        if cached_routine is not None:
            print(f"Reusing exact routine solution for k={routine_vans}.")
            shutil.copyfile(cached_routine, routine_csv)
        else:
            run_optimizer(county=county, state=state, trip_legs_csv=trip_legs_csv, poi_csv=poi_csv, output_csv=routine_csv, data_dir=data_dir, k_min=routine_vans, k_max=routine_vans, coverage_target=routine_coverage_target, time_limit_seconds=time_limit_seconds, max_distance_pairs=max_distance_pairs, enable_clustering=enable_clustering, min_van_separation_km=min_van_separation_km, prepared_optimizer=prepared_routine_optimizer, parking_csv=prepared_parking_csv, healthcare_csv=prepared_healthcare_csv)
            if routine_cache is not None:
                routine_cache[routine_vans] = routine_csv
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
    summary.write_text(json.dumps({"total_van_budget": total_van_budget, "mua_van_fraction": mua_van_fraction, "routine_van_budget": routine_vans, "mua_van_budget": mua_vans, "mua_vans_reassigned_to_routine": mua_reassigned_to_routine, "routine_coverage_target": routine_coverage_target, "mua_home_coverage_target": mua_coverage_target, "min_van_separation_km": min_van_separation_km, "mua_infeasibility_policy": mua_infeasibility_policy, "mua_allocation_status": mua_result.get("allocation_status", "NOT_ALLOCATED"), "mua_requested_van_count": int(mua_result.get("requested_mobile_van_count") or 0), "mua_placed_van_count": int(mua_result.get("mobile_van_count") or 0), "mua_infeasibility_reason": mua_result.get("infeasibility_reason", ""), "demand_estimation_status": demand_status, "site_demand_estimates_csv": demand_csv.name if demand_status != "UNAVAILABLE" else "", "routine_solution_csv": routine_csv.name, "mua_solution_csv": mua_csv.name}, indent=2), encoding="utf-8")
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


def triangle_mua_fraction(profile: EpsilonTriangleProfile) -> float:
    """Map a triangle point to its dedicated MUA-van share.

    The coverage/desert edge allocates vans in proportion to its two weights.
    The resource-only vertex has no service preference, so it uses an even
    split when a two-way split is possible.
    """

    service_weight = profile.coverage_weight + profile.desert_weight
    return profile.desert_weight / service_weight if service_weight else 0.5


def _triangle_fleet_cap(profile: EpsilonTriangleProfile, k_min: int, k_max: int) -> int:
    return int(k_max - profile.resource_weight * (k_max - k_min) + .5)


def write_split_triangle_csv(
    profiles: list[tuple[EpsilonTriangleProfile, int, float, dict[str, Path]]], output_csv: str | Path,
) -> Path:
    """Flatten split routine/MUA placements for the barycentric map."""

    destination = Path(output_csv); destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ("solution_id", "profile_id", "coverage_weight", "desert_weight", "resource_weight", "fleet_cap", "mua_van_fraction", "routine_van_count", "mua_van_count", "routine_radius_km", "routine_coverage_target", "mua_radius_km", "mua_coverage_target", "mua_home_residents_covered_pct", "solver_status", "site_id", "site_name", "longitude", "latitude", "row_type")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for profile, fleet_cap, fraction, paths in profiles:
            allocation = json.loads(paths["allocation"].read_text(encoding="utf-8"))
            with paths["routine"].open(newline="", encoding="utf-8-sig") as source_handle:
                routine_rows = list(csv.DictReader(source_handle))
            with paths["mua"].open(newline="", encoding="utf-8-sig") as source_handle:
                mua_rows = list(csv.DictReader(source_handle))
            routine_summary = routine_rows[0] if routine_rows else {}
            mua_summary = mua_rows[0] if mua_rows else {}
            try:
                mua_percent = 100 * int(mua_summary.get("mua_covered_residents") or 0) / int(mua_summary.get("mua_total_residents") or 0)
            except ZeroDivisionError:
                mua_percent = 0.0
            common = {
                "solution_id": profile.profile_id, "profile_id": profile.profile_id,
                "coverage_weight": f"{profile.coverage_weight:.6g}", "desert_weight": f"{profile.desert_weight:.6g}", "resource_weight": f"{profile.resource_weight:.6g}",
                "fleet_cap": fleet_cap, "mua_van_fraction": f"{fraction:.6g}",
                "routine_van_count": allocation["routine_van_budget"], "mua_van_count": allocation["mua_placed_van_count"],
                "routine_radius_km": routine_summary.get("radius_km", ""), "routine_coverage_target": allocation.get("routine_coverage_target", ""),
                "mua_radius_km": mua_summary.get("radius_km", ""), "mua_coverage_target": allocation.get("mua_home_coverage_target", ""),
                "mua_home_residents_covered_pct": f"{mua_percent:.6g}",
                "solver_status": allocation.get("mua_allocation_status", "UNKNOWN"),
            }
            wrote_site = False
            for name, row_type in (("routine", "routine_van"), ("mua", "mua_van")):
                source_rows = routine_rows if name == "routine" else mua_rows
                for row in source_rows:
                    site_id = (row.get("site_id") or "").strip()
                    if not site_id or not row.get("longitude") or not row.get("latitude"):
                        continue
                    writer.writerow({**common, "site_id": site_id, "site_name": row.get("site_name") or site_id, "longitude": row["longitude"], "latitude": row["latitude"], "row_type": row_type})
                    wrote_site = True
            if not wrote_site:
                writer.writerow({**common, "site_id": "", "site_name": "", "longitude": "", "latitude": "", "row_type": "summary"})
    return destination


def optimize_split_fleet_triangle(*, county: str, state: str, trip_legs_csv: str | Path, poi_csv: str | Path, population_csv: str | Path, output_dir: str | Path, output_csv: str | Path, k_min: int = 1, k_max: int = 6, **kwargs: object) -> Path:
    """Run the ten fixed triangle profiles as dedicated routine/MUA splits."""

    if k_min < 1 or k_max < k_min:
        raise ValueError("Require 1 <= k_min <= k_max for a split-fleet triangle")
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    # All routine profiles share mobility and facility inputs.  Preparing this
    # exact model once avoids rebuilding its distance matrix per triangle point.
    routine_optimizer, parking_csv, healthcare_csv = prepare_mobile_van_optimizer(
        county=county, state=state, trip_legs_csv=trip_legs_csv, poi_csv=poi_csv,
        data_dir=kwargs.get("data_dir", "data"),
        max_distance_pairs=int(kwargs.get("max_distance_pairs", 10_000_000)),
        enable_clustering=bool(kwargs.get("enable_clustering", False)),
        min_van_separation_km=float(kwargs.get("min_van_separation_km", DEFAULT_MIN_VAN_SEPARATION_KM)),
    )
    routine_cache: dict[int, Path] = {}
    mua_cache: dict[int, Path] = {}
    completed: list[tuple[EpsilonTriangleProfile, int, float, dict[str, Path]]] = []
    for profile in EPSILON_TRIANGLE_PROFILES:
        fleet_cap = _triangle_fleet_cap(profile, k_min, k_max)
        fraction = triangle_mua_fraction(profile)
        print(f"Triangle {profile.profile_id}: total {fleet_cap} vans; MUA fraction {fraction:.0%}.")
        paths = optimize_split_fleet(
            county=county, state=state, trip_legs_csv=trip_legs_csv, poi_csv=poi_csv,
            population_csv=population_csv, output_dir=root / profile.profile_id,
            total_van_budget=fleet_cap, mua_van_fraction=fraction, **kwargs,
            prepared_routine_optimizer=routine_optimizer,
            prepared_parking_csv=parking_csv, prepared_healthcare_csv=healthcare_csv,
            routine_cache=routine_cache, mua_cache=mua_cache,
        )
        completed.append((profile, fleet_cap, fraction, paths))
    return write_split_triangle_csv(completed, output_csv)


def optimize_fixed_fleet_allocation_frontier(*, county: str, state: str, trip_legs_csv: str | Path, poi_csv: str | Path, population_csv: str | Path, output_dir: str | Path, total_van_budget: int, **kwargs: object) -> Path:
    """Evaluate every integer routine/MUA split for one fixed total fleet."""

    if total_van_budget < 1:
        raise ValueError("total_van_budget must be at least 1")
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    completed: list[tuple[EpsilonTriangleProfile, int, float, dict[str, Path]]] = []
    for mua_vans in range(total_van_budget + 1):
        routine_vans = total_van_budget - mua_vans
        profile = EpsilonTriangleProfile(f"k{total_van_budget}_routine{routine_vans}_mua{mua_vans}", routine_vans / total_van_budget, mua_vans / total_van_budget, 0.0)
        fraction = mua_vans / total_van_budget
        print(f"Allocation {profile.profile_id}: {routine_vans} routine + {mua_vans} MUA vans.")
        paths = optimize_split_fleet(
            county=county, state=state, trip_legs_csv=trip_legs_csv, poi_csv=poi_csv,
            population_csv=population_csv, output_dir=root / profile.profile_id,
            total_van_budget=total_van_budget, mua_van_fraction=fraction, **kwargs,
        )
        completed.append((profile, total_van_budget, fraction, paths))
    return write_split_triangle_csv(completed, root / "allocation_frontier.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split one van fleet between routine-trip and MUA home-access optimization.")
    parser.add_argument("--county", required=True); parser.add_argument("--state", required=True)
    parser.add_argument("--trip-legs", required=True); parser.add_argument("--pois", required=True); parser.add_argument("--population", required=True); parser.add_argument("--output-dir", required=True)
    parser.add_argument("--k-min", type=int, required=True, help="minimum total fleet budget (at least 1)"); parser.add_argument("--k-max", type=int, required=True, help="maximum total fleet budget")
    parser.add_argument("--mua-van-fraction", type=float, default=1 / 3)
    parser.add_argument("--split-triangle-frontier", action="store_true", help="run the fixed 10-profile coverage/MUA/resources split-fleet triangle")
    parser.add_argument("--routine-coverage-target", type=float, default=.95); parser.add_argument("--mua-coverage-target", type=float, default=.95)
    parser.add_argument("--data-dir", default="data"); parser.add_argument("--time-limit-seconds", type=int, default=30); parser.add_argument("--max-distance-pairs", type=int, default=10_000_000); parser.add_argument("--enable-clustering", action="store_true")
    parser.add_argument("--min-van-separation-km", type=float, default=DEFAULT_MIN_VAN_SEPARATION_KM, help="minimum distance between routine vans and between MUA vans; set 0 to disable")
    parser.add_argument("--mua-infeasibility-policy", choices=("underfill", "strict"), default="underfill", help="underfill deploys the maximum feasible MUA sites; strict stops on an MUA shortfall")
    args = parser.parse_args()
    common = dict(county=args.county, state=args.state, trip_legs_csv=args.trip_legs, poi_csv=args.pois, population_csv=args.population, output_dir=args.output_dir, routine_coverage_target=args.routine_coverage_target, mua_coverage_target=args.mua_coverage_target, data_dir=args.data_dir, time_limit_seconds=args.time_limit_seconds, max_distance_pairs=args.max_distance_pairs, enable_clustering=args.enable_clustering, min_van_separation_km=args.min_van_separation_km, mua_infeasibility_policy=args.mua_infeasibility_policy)
    if args.split_triangle_frontier:
        output = optimize_split_fleet_triangle(k_min=args.k_min, k_max=args.k_max, output_csv=Path(args.output_dir) / "split_triangle.csv", **common)
        county_key = DatasetDownloader._safe_name(f"{args.county}_{args.state}")
        cached_data = Path(args.data_dir) / "web"
        triangle_map = generate_epsilon_triangle_map(output, cached_data / "osm" / f"{county_key}_healthcare_locations.csv", mua_geojson=cached_data / "hrsa" / f"{county_key}_mua.geojson")
        plots = generate_split_triangle_tradeoff_plots(output)
        print(f"Split triangle CSV: {output}")
        print(f"Interactive split-fleet map: {triangle_map}")
        for name, path in plots.items(): print(f"{name}: {path}")
        return
    paths = optimize_split_fleet_frontier(k_min=args.k_min, k_max=args.k_max, mua_van_fraction=args.mua_van_fraction, **common)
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
