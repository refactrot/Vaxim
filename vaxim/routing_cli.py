"""Command-line adapter from Vaxim site/depot CSVs to a route-plan JSON."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path

from .routing import Depot, NoPathError, RoadGraph, RoutingOptions, VaccinationStop, load_road_graph, plan_routes


def _load_depots(path: str | Path) -> list[Depot]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        depots = [
            Depot(
                f"depot:{(row.get('source_id') or '').strip()}",
                float(row["latitude"]),
                float(row["longitude"]),
            )
            for row in csv.DictReader(handle)
            if (row.get("source_id") or "").strip() and row.get("latitude") and row.get("longitude")
        ]
    if not depots:
        raise ValueError(f"No coordinate-bearing depots found in {path}")
    return depots


def _load_stops(path: str | Path, *, van_capacity: int, service_minutes_per_visit: int) -> list[VaccinationStop]:
    """Load site demand, splitting a site into capacity-sized repeat visits."""

    site_demand: dict[str, tuple[float, float, int, str]] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for line_number, row in enumerate(csv.DictReader(handle), 2):
            site_id = (row.get("site_id") or "").strip()
            site_name = (row.get("site_name") or site_id).strip()
            try:
                demand = math.ceil(float(row["estimated_vaccine_users"]))
                latitude, longitude = float(row["latitude"]), float(row["longitude"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid site demand CSV line {line_number}") from exc
            if not site_id or demand < 1:
                continue
            previous = site_demand.get(site_id)
            if previous is not None and previous[:2] != (latitude, longitude):
                raise ValueError(f"Site {site_id!r} has conflicting coordinates in {path}")
            site_demand[site_id] = (latitude, longitude, demand + (previous[2] if previous else 0), site_name)

    stops: list[VaccinationStop] = []
    for site_id, (latitude, longitude, demand, site_name) in sorted(site_demand.items()):
        for visit_number, delivered in enumerate(range(0, demand, van_capacity), 1):
            doses = min(van_capacity, demand - delivered)
            stops.append(VaccinationStop(
                f"stop:{site_id}#visit-{visit_number:03d}", latitude, longitude,
                doses_required=doses, service_minutes=service_minutes_per_visit, display_name=site_name,
            ))
    if not stops:
        raise ValueError(f"No positive-demand sites found in {path}")
    return stops


def _road_travel_minutes(
    depots: list[Depot], stops: list[VaccinationStop], graph: RoadGraph, speed_kph: float,
) -> dict[str, int]:
    """Build directed route costs from A* edge lengths, caching snapped node pairs."""

    locations = [*depots, *stops]
    coordinates = {
        item.depot_id if isinstance(item, Depot) else item.stop_id: (item.latitude, item.longitude)
        for item in locations
    }
    snapped = {identifier: graph.nearest_node(point) for identifier, point in coordinates.items()}
    costs: dict[tuple[str, str], int | None] = {}

    def minutes(origin: str, destination: str) -> int | None:
        key = (snapped[origin], snapped[destination])
        if key not in costs:
            try:
                _path, meters = graph.shortest_path(coordinates[origin], coordinates[destination])
                costs[key] = max(1, math.ceil(meters / 1000 / speed_kph * 60))
            except NoPathError:
                costs[key] = None
        return costs[key]

    matrix: dict[str, int] = {}
    for depot in depots:
        for stop in stops:
            for origin, destination in ((depot.depot_id, stop.stop_id), (stop.stop_id, depot.depot_id)):
                value = minutes(origin, destination)
                if value is not None:
                    matrix[f"{origin}|{destination}"] = value
    for origin in stops:
        for destination in stops:
            if origin.stop_id != destination.stop_id:
                value = minutes(origin.stop_id, destination.stop_id)
                if value is not None:
                    matrix[f"{origin.stop_id}|{destination.stop_id}"] = value
    return matrix


def _select_depots(depots: list[Depot], stops: list[VaccinationStop], maximum: int) -> list[Depot]:
    """Keep the closest depot candidates before expensive road-path expansion."""

    if maximum == 0 or len(depots) <= maximum:
        return depots
    return sorted(
        depots,
        key=lambda depot: (
            min((depot.latitude - stop.latitude) ** 2 + (depot.longitude - stop.longitude) ** 2 for stop in stops),
            depot.depot_id,
        ),
    )[:maximum]


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a mobile-vaccination route schedule from Vaxim CSV outputs.")
    parser.add_argument("--site-demand", required=True, help="site_demand_estimates.csv from split-fleet optimization")
    parser.add_argument("--depots", required=True, help="county healthcare locations CSV")
    parser.add_argument("--output", required=True, help="destination schedule JSON")
    parser.add_argument("--start-date", required=True, help="campaign start date (YYYY-MM-DD)")
    parser.add_argument("--horizon-days", required=True, type=int)
    parser.add_argument("--van-count", required=True, type=int)
    parser.add_argument("--van-dose-capacity", required=True, type=int)
    parser.add_argument("--daily-route-minutes", type=int, default=480)
    parser.add_argument("--service-minutes-per-visit", type=int, default=120)
    parser.add_argument("--solver-time-limit-seconds", type=float, default=0.02, help="per-candidate OR-Tools search budget")
    parser.add_argument("--road-edges", help="optional directed OSM road-edge CSV; enables A*-based travel estimates")
    parser.add_argument("--road-speed-kph", type=float, default=40.0, help="assumed average road speed when --road-edges is used")
    parser.add_argument("--max-depots", type=int, default=5, help="nearest depots retained for routing; use 0 for every depot")
    args = parser.parse_args()
    if args.service_minutes_per_visit < 0 or args.van_dose_capacity < 1:
        parser.error("--service-minutes-per-visit must be nonnegative and --van-dose-capacity must be positive")
    if args.road_speed_kph <= 0 or args.solver_time_limit_seconds <= 0:
        parser.error("--road-speed-kph and --solver-time-limit-seconds must be positive")
    if args.max_depots < 0:
        parser.error("--max-depots must be nonnegative")
    depots = _load_depots(args.depots)
    stops = _load_stops(
        args.site_demand,
        van_capacity=args.van_dose_capacity,
        service_minutes_per_visit=args.service_minutes_per_visit,
    )
    depots = _select_depots(depots, stops, args.max_depots)
    print(f"Depot candidates retained: {len(depots):,}.")
    travel_minutes = None
    if args.road_edges:
        print("Building A*-based road travel-time matrix...")
        travel_minutes = _road_travel_minutes(depots, stops, load_road_graph(args.road_edges), args.road_speed_kph)
        print(f"Road travel matrix: {len(travel_minutes):,} directed pairs.")
    plan = plan_routes(
        args.start_date, args.horizon_days, args.van_count, depots, stops,
        RoutingOptions(args.van_dose_capacity, args.daily_route_minutes, solver_time_limit_seconds=args.solver_time_limit_seconds), travel_minutes=travel_minutes,
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(asdict(plan), default=str, indent=2), encoding="utf-8")
    print(f"Schedule: {destination}")
    print(f"Status: {plan.solver_status}; trips: {len(plan.trips):,}; unscheduled visits: {len(plan.unscheduled_stops):,}")


if __name__ == "__main__":
    main()
