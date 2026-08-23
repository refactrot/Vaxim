"""Mobile vaccination-clinic placement using the ClientCover formulation.

The implementation follows Li et al. (AAMAS 2022): an agent is covered when
at least one of the activity locations they visit is within a chosen radius of
either an existing healthcare facility or a selected mobile-van parking site.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import math
from array import array
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping


EARTH_RADIUS_KM = 6371.0088
_COORDINATE_FIELDS = ("longitude", "latitude")
DEFAULT_MAX_DISTANCE_PAIRS = 10_000_000
DEFAULT_CLUSTER_RADIUS_KM = 0.25


class OptimizationError(RuntimeError):
    """Raised when optimizer inputs are invalid or the MILP cannot be solved."""


@dataclass(frozen=True)
class CampaignInput:
    """Compatibility placeholder for the separate route-planning workflow.

    The mobility ClientCover optimizer deliberately has a different input model
    from the existing campaign-inventory chatbot.
    """

    inventory_path: str


@dataclass(frozen=True)
class Location:
    """A named geographic location from a POI, parking, or healthcare CSV."""

    location_id: str
    longitude: float
    latitude: float
    name: str = ""
    metadata: Mapping[str, str] | None = None


@dataclass(frozen=True)
class OptimizationResult:
    """A radius/budget solution returned by :class:`MobileVaccinationOptimizer`."""

    budget: int
    radius_km: float
    selected_sites: tuple[Location, ...]
    covered_clients: int
    target_clients: int
    healthcare_covered_clients: int
    total_clients: int
    solver_status: str

    @property
    def solution_id(self) -> str:
        return f"k{self.budget}_r{self.radius_km:.6f}"


def geodesic_distance_km(longitude_a: float, latitude_a: float, longitude_b: float, latitude_b: float) -> float:
    """Return great-circle distance in kilometers using the haversine formula."""

    lon_a, lat_a, lon_b, lat_b = map(math.radians, (longitude_a, latitude_a, longitude_b, latitude_b))
    delta_lat, delta_lon = lat_b - lat_a, lon_b - lon_a
    value = math.sin(delta_lat / 2) ** 2 + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta_lon / 2) ** 2
    return EARTH_RADIUS_KM * 2 * math.asin(min(1.0, math.sqrt(value)))


def _read_locations(path: str | Path, *, id_field: str, label: str, allow_empty: bool = False, collapse_identical_duplicates: bool = False) -> dict[str, Location]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"{label} CSV was not found: {source}")
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        required = {id_field, *_COORDINATE_FIELDS}
        missing = required - fields
        if missing:
            raise OptimizationError(f"{label} CSV {source} is missing columns: {', '.join(sorted(missing))}")
        locations: dict[str, Location] = {}
        for line_number, row in enumerate(reader, 2):
            location_id = (row.get(id_field) or "").strip()
            if not location_id:
                raise OptimizationError(f"{label} CSV {source} has an empty {id_field} at line {line_number}")
            try:
                longitude, latitude = float(row["longitude"]), float(row["latitude"])
            except (TypeError, ValueError) as exc:
                raise OptimizationError(f"{label} CSV {source} has invalid coordinates at line {line_number}") from exc
            if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
                raise OptimizationError(f"{label} CSV {source} has out-of-range coordinates at line {line_number}")
            existing = locations.get(location_id)
            if existing:
                if collapse_identical_duplicates and existing.longitude == longitude and existing.latitude == latitude:
                    continue
                raise OptimizationError(f"{label} CSV {source} has duplicate {id_field} {location_id!r}")
            locations[location_id] = Location(location_id, longitude, latitude, (row.get("name") or "").strip(), dict(row))
    if not locations and not allow_empty:
        raise OptimizationError(f"{label} CSV {source} contains no locations")
    return locations


def load_poi_locations(path: str | Path) -> dict[str, Location]:
    """Load POI coordinates keyed by the mobility catalog's ``poi_id``."""
    # The mobility catalog can assign one physical OSM POI to more than one
    # activity category. It is still one activity location for ClientCover.
    return _read_locations(path, id_field="poi_id", label="POI", collapse_identical_duplicates=True)


def load_parking_locations(path: str | Path) -> dict[str, Location]:
    """Load OSM parking candidates keyed by their stable ``source_id``."""
    return _read_locations(path, id_field="source_id", label="parking")


def load_healthcare_locations(path: str | Path) -> dict[str, Location]:
    """Load existing OSM healthcare facilities keyed by ``source_id``."""
    return _read_locations(path, id_field="source_id", label="healthcare", allow_empty=True)


def load_client_activity_locations(trip_legs_csv: str | Path, poi_locations: Mapping[str, Location]) -> dict[str, frozenset[str]]:
    """Build each agent's unique set of catalogued activity POI IDs from trip legs.

    Home IDs are intentionally skipped because they are not activity POIs in the
    catalog; any valid origin or destination POI is retained.
    """

    source = Path(trip_legs_csv)
    if not source.is_file():
        raise FileNotFoundError(f"Trip-leg CSV was not found: {source}")
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = {"agent_id", "origin_poi_id", "destination_poi_id"} - fields
        if missing:
            raise OptimizationError(f"Trip-leg CSV {source} is missing columns: {', '.join(sorted(missing))}")
        activities: dict[str, set[str]] = defaultdict(set)
        for line_number, row in enumerate(reader, 2):
            client_id = (row.get("agent_id") or "").strip()
            if not client_id:
                raise OptimizationError(f"Trip-leg CSV {source} has an empty agent_id at line {line_number}")
            for poi_id in ((row.get("origin_poi_id") or "").strip(), (row.get("destination_poi_id") or "").strip()):
                if poi_id in poi_locations:
                    activities[client_id].add(poi_id)
    result = {client_id: frozenset(pois) for client_id, pois in activities.items() if pois}
    if not result:
        raise OptimizationError("No trip-leg POI IDs matched the supplied POI catalog")
    return result


def _print_progress(label: str, current: int, total: int, *, last: int = -1) -> int:
    """Render a compact progress bar and return the displayed percentage."""
    percent = int(100 * current / total) if total else 100
    if percent == last and current != total:
        return last
    width = 28
    filled = round(width * percent / 100)
    print(f"\r{label}: [{'#' * filled}{'-' * (width - filled)}] {current:,}/{total:,} ({percent}%)", end="", flush=True)
    if current == total:
        print(flush=True)
    return percent


def compute_distance_matrix(activity_locations: Mapping[str, Location], facility_locations: Iterable[Location], *, progress_label: str | None = None) -> dict[str, array]:
    """Calculate activity-to-facility distances once, retaining compact float rows."""

    facilities = tuple(facility_locations)
    if not facilities:
        return {activity_id: array("d") for activity_id in activity_locations}
    matrix: dict[str, array] = {}
    total, last = len(activity_locations), -1
    for index, (activity_id, activity) in enumerate(activity_locations.items(), 1):
        matrix[activity_id] = array("d", (geodesic_distance_km(activity.longitude, activity.latitude, facility.longitude, facility.latitude) for facility in facilities))
        if progress_label:
            last = _print_progress(progress_label, index, total, last=last)
    return matrix


def build_distance_lookup(*matrices: Mapping[str, array]) -> list[float]:
    """Return the ascending unique radius thresholds at which coverage can change."""

    # Rounding avoids insignificant platform-level differences splitting an
    # otherwise identical geographic threshold into separate binary-search keys.
    distances = {round(distance, 9) for matrix in matrices for row in matrix.values() for distance in row}
    if not distances:
        raise OptimizationError("No facility-distance values are available for ClientCover search")
    return sorted(distances)


def cluster_activity_locations(
    activity_locations: Mapping[str, Location],
    radius_km: float = DEFAULT_CLUSTER_RADIUS_KM,
) -> tuple[dict[str, Location], dict[str, str]]:
    """Greedily cluster activity locations within ``radius_km``.

    This is the paper's privacy/scalability preprocessing idea: each selected
    activity location becomes a cluster center and covers nearby activity
    locations. A spatial grid avoids comparing every pair in the county.
    """

    if radius_km <= 0:
        raise ValueError("cluster radius must be positive")
    locations = list(activity_locations.values())
    if not locations:
        return {}, {}
    max_abs_latitude = max(abs(location.latitude) for location in locations)
    latitude_cell = radius_km / 111.0
    longitude_cell = radius_km / max(111.0 * math.cos(math.radians(max_abs_latitude)), 0.01)
    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, location in enumerate(locations):
        grid[(math.floor(location.latitude / latitude_cell), math.floor(location.longitude / longitude_cell))].append(index)
    neighborhoods: list[set[int]] = []
    for location in locations:
        latitude_key, longitude_key = math.floor(location.latitude / latitude_cell), math.floor(location.longitude / longitude_cell)
        nearby: set[int] = set()
        for latitude_offset in range(-2, 3):
            for longitude_offset in range(-2, 3):
                for candidate_index in grid.get((latitude_key + latitude_offset, longitude_key + longitude_offset), ()):
                    candidate = locations[candidate_index]
                    if geodesic_distance_km(location.longitude, location.latitude, candidate.longitude, candidate.latitude) <= radius_km:
                        nearby.add(candidate_index)
        neighborhoods.append(nearby)
    queue = [(-len(neighborhood), index) for index, neighborhood in enumerate(neighborhoods)]
    heapq.heapify(queue)
    covered: set[int] = set()
    assignment: dict[str, str] = {}
    centers: dict[str, Location] = {}
    while len(covered) < len(locations):
        _negative_count, center_index = heapq.heappop(queue)
        newly_covered = neighborhoods[center_index] - covered
        if not newly_covered:
            continue
        current_count = len(newly_covered)
        if queue and current_count < -queue[0][0]:
            heapq.heappush(queue, (-current_count, center_index))
            continue
        center = locations[center_index]
        cluster_id = f"cluster:{center.location_id}"
        centers[cluster_id] = Location(cluster_id, center.longitude, center.latitude, center.name, center.metadata)
        for member_index in newly_covered:
            assignment[locations[member_index].location_id] = cluster_id
        covered.update(newly_covered)
    return centers, assignment


def remap_client_activities(client_activities: Mapping[str, frozenset[str]], assignment: Mapping[str, str]) -> dict[str, frozenset[str]]:
    """Replace original activity IDs with their selected cluster-center IDs."""
    return {client_id: frozenset(assignment[activity_id] for activity_id in activities) for client_id, activities in client_activities.items()}


class MobileVaccinationOptimizer:
    """Cached ClientCover model for one county's mobility and facility data."""

    def __init__(self, client_activities: Mapping[str, frozenset[str]], poi_locations: Mapping[str, Location], parking_sites: Mapping[str, Location], healthcare_sites: Mapping[str, Location], *, verbose: bool = False, max_distance_pairs: int = DEFAULT_MAX_DISTANCE_PAIRS, cluster_radius_km: float = DEFAULT_CLUSTER_RADIUS_KM):
        if not parking_sites:
            raise OptimizationError("At least one candidate parking location is required")
        self.verbose = verbose
        if max_distance_pairs < 1:
            raise ValueError("max_distance_pairs must be at least 1")
        self.client_activities = dict(client_activities)
        self.client_ids = tuple(sorted(client_activities))
        self.poi_locations = {poi_id: poi_locations[poi_id] for pois in client_activities.values() for poi_id in pois}
        self.parking_sites = tuple(parking_sites.values())
        self.healthcare_sites = tuple(healthcare_sites.values())
        self.cluster_radius_km: float | None = None
        distance_pairs = len(self.poi_locations) * (len(self.parking_sites) + len(self.healthcare_sites))
        if distance_pairs > max_distance_pairs:
            if self.verbose:
                print(f"Distance preparation would require {distance_pairs:,} pairs (limit {max_distance_pairs:,}); clustering activity locations within {cluster_radius_km:.3f} km.")
            centers, assignment = cluster_activity_locations(self.poi_locations, cluster_radius_km)
            self.client_activities = remap_client_activities(self.client_activities, assignment)
            self.poi_locations = centers
            self.cluster_radius_km = cluster_radius_km
            clustered_pairs = len(self.poi_locations) * (len(self.parking_sites) + len(self.healthcare_sites))
            if self.verbose:
                print(f"Clustered to {len(self.poi_locations):,} activity locations ({clustered_pairs:,} distance pairs).")
            if clustered_pairs > max_distance_pairs:
                raise OptimizationError(
                    f"Clustering at {cluster_radius_km:.3f} km still leaves {clustered_pairs:,} distance pairs, "
                    f"above the configured safety limit of {max_distance_pairs:,}. Refusing to allocate the full "
                    "distance matrix; increase --cluster-radius-km or choose a larger --max-distance-pairs only "
                    "when sufficient memory is available."
                )
        if self.verbose:
            print(f"Loaded {len(self.client_ids):,} clients, {len(self.poi_locations):,} visited activity locations, {len(self.parking_sites):,} parking candidates, and {len(self.healthcare_sites):,} healthcare locations.")
        self.parking_distances = compute_distance_matrix(self.poi_locations, self.parking_sites, progress_label="Preparing activity-to-parking distances" if self.verbose else None)
        self.healthcare_distances = compute_distance_matrix(self.poi_locations, self.healthcare_sites, progress_label="Preparing activity-to-healthcare distances" if self.verbose else None)
        if self.verbose:
            print("Building the sorted unique radius lookup...")
        self.dist_list = build_distance_lookup(self.parking_distances, self.healthcare_distances)
        if self.verbose:
            print(f"Prepared {len(self.dist_list):,} unique radius thresholds.")

    @classmethod
    def from_csv(cls, trip_legs_csv: str | Path, poi_csv: str | Path, parking_csv: str | Path, healthcare_csv: str | Path, *, verbose: bool = False, max_distance_pairs: int = DEFAULT_MAX_DISTANCE_PAIRS, cluster_radius_km: float = DEFAULT_CLUSTER_RADIUS_KM) -> "MobileVaccinationOptimizer":
        pois = load_poi_locations(poi_csv)
        return cls(load_client_activity_locations(trip_legs_csv, pois), pois, load_parking_locations(parking_csv), load_healthcare_locations(healthcare_csv), verbose=verbose, max_distance_pairs=max_distance_pairs, cluster_radius_km=cluster_radius_km)

    def build_coverage_sets(self, radius_km: float) -> tuple[list[set[str]], set[str]]:
        """Return client sets covered by each parking site and fixed healthcare."""

        if radius_km < 0:
            raise ValueError("radius_km must be non-negative")
        candidate_sets = [set() for _ in self.parking_sites]
        healthcare_covered: set[str] = set()
        total, last = len(self.client_activities), -1
        for client_index, (client_id, activity_ids) in enumerate(self.client_activities.items(), 1):
            for activity_id in activity_ids:
                for site_index, distance in enumerate(self.parking_distances[activity_id]):
                    if distance <= radius_km + 1e-9:
                        candidate_sets[site_index].add(client_id)
                if any(distance <= radius_km + 1e-9 for distance in self.healthcare_distances[activity_id]):
                    healthcare_covered.add(client_id)
                    break
            if self.verbose:
                last = _print_progress(f"Building coverage sets at {radius_km:.3f} km", client_index, total, last=last)
        return candidate_sets, healthcare_covered

    def solve_set_cover(self, radius_km: float, coverage_target: float = 1.0, time_limit_seconds: int | None = None) -> OptimizationResult:
        """Minimize mobile sites at ``radius_km`` using an exact CP-SAT set cover.

        Fixed healthcare coverage is counted before the model. For partial
        coverage, client indicator variables let the model choose the remaining
        outliers globally rather than requiring every client constraint.
        """

        if not 0 < coverage_target <= 1:
            raise ValueError("coverage_target must be in (0, 1]")
        try:
            from ortools.sat.python import cp_model
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise OptimizationError("OR-Tools is required; install requirements.txt") from exc
        if self.verbose:
            print(f"\nSolving exact set cover at radius {radius_km:.6f} km (target {coverage_target:.0%})...")
        coverage_sets, healthcare_covered = self.build_coverage_sets(radius_km)
        total_clients = len(self.client_ids)
        target_clients = math.ceil(total_clients * coverage_target)
        uncovered_ids = [client for client in self.client_ids if client not in healthcare_covered]
        by_client: dict[str, list[int]] = defaultdict(list)
        for site_index, covered in enumerate(coverage_sets):
            for client_id in covered:
                if client_id not in healthcare_covered:
                    by_client[client_id].append(site_index)
        model = cp_model.CpModel()
        sites = [model.NewBoolVar(f"site_{index}") for index in range(len(self.parking_sites))]
        covered = {client_id: model.NewBoolVar(f"covered_{client_id}") for client_id in uncovered_ids}
        for client_id in uncovered_ids:
            choices = by_client.get(client_id, [])
            if choices:
                model.Add(covered[client_id] <= sum(sites[index] for index in choices))
            else:
                model.Add(covered[client_id] == 0)
            if coverage_target == 1.0:
                model.Add(covered[client_id] == 1)
        model.Add(len(healthcare_covered) + sum(covered.values()) >= target_clients)
        model.Minimize(sum(sites))
        solver = cp_model.CpSolver()
        if time_limit_seconds:
            solver.parameters.max_time_in_seconds = time_limit_seconds
        solver.parameters.num_search_workers = 1
        status = solver.Solve(model)
        status_name = solver.StatusName(status)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            if self.verbose:
                print(f"Set-cover status: {status_name}")
            raise OptimizationError(f"Set-cover solver returned {status_name} at radius {radius_km:.6f} km")
        selected = tuple(site for index, site in enumerate(self.parking_sites) if solver.Value(sites[index]))
        covered_clients = len(healthcare_covered) + sum(solver.Value(variable) for variable in covered.values())
        result = OptimizationResult(len(selected), radius_km, selected, covered_clients, target_clients, len(healthcare_covered), total_clients, status_name)
        if self.verbose:
            print(f"Set-cover status: {status_name}; {len(selected)} mobile vans cover {covered_clients:,}/{total_clients:,} clients ({len(healthcare_covered):,} via existing healthcare).")
        return result

    def find_min_radius(self, budget: int, coverage_target: float = 1.0, time_limit_seconds: int | None = None) -> OptimizationResult:
        """Binary-search the smallest distance threshold feasible within ``budget`` vans."""

        if budget < 0:
            raise ValueError("budget must be non-negative")
        low, high, best = 0, len(self.dist_list) - 1, None
        while low <= high:
            middle = (low + high) // 2
            if self.verbose:
                print(f"\nBudget {budget}: binary-search threshold {middle + 1:,}/{len(self.dist_list):,} ({self.dist_list[middle]:.6f} km).")
            try:
                result = self.solve_set_cover(self.dist_list[middle], coverage_target, time_limit_seconds)
            except OptimizationError as exc:
                # A radius can be infeasible before any parking ball reaches a
                # particular client. It is simply too tight for this search.
                if "solver returned INFEASIBLE" in str(exc):
                    low = middle + 1
                    continue
                raise
            if result.budget <= budget:
                best, high = result, middle - 1
            else:
                low = middle + 1
        if best is None:
            raise OptimizationError(f"No solution meets the coverage target with {budget} mobile vans")
        result = OptimizationResult(budget, best.radius_km, best.selected_sites, best.covered_clients, best.target_clients, best.healthcare_covered_clients, best.total_clients, best.solver_status)
        if self.verbose:
            print(f"Budget {budget} complete: minimum radius {result.radius_km:.6f} km using {len(result.selected_sites)} mobile vans.")
        return result

    def pareto_frontier(self, k_min: int, k_max: int, coverage_target: float = 1.0, time_limit_seconds: int | None = None) -> list[OptimizationResult]:
        """Return ClientCover solutions for every inclusive mobile-van budget."""
        if k_min < 0 or k_max < k_min:
            raise ValueError("Require 0 <= k_min <= k_max")
        results: list[OptimizationResult] = []
        total = k_max - k_min + 1
        for index, budget in enumerate(range(k_min, k_max + 1), 1):
            if self.verbose:
                print(f"\n=== Pareto frontier budget {index}/{total}: k={budget} ===")
            results.append(self.find_min_radius(budget, coverage_target, time_limit_seconds))
        return results


def solve_set_cover(optimizer: MobileVaccinationOptimizer, radius_km: float, coverage_target: float = 1.0, time_limit_seconds: int | None = None) -> OptimizationResult:
    """Public functional form of :meth:`MobileVaccinationOptimizer.solve_set_cover`."""
    return optimizer.solve_set_cover(radius_km, coverage_target, time_limit_seconds)


def find_min_radius(optimizer: MobileVaccinationOptimizer, budget: int, coverage_target: float = 1.0, time_limit_seconds: int | None = None) -> OptimizationResult:
    """Public functional form of the ClientCover binary search."""
    return optimizer.find_min_radius(budget, coverage_target, time_limit_seconds)


def generate_pareto_frontier(optimizer: MobileVaccinationOptimizer, k_min: int, k_max: int, coverage_target: float = 1.0, time_limit_seconds: int | None = None) -> list[OptimizationResult]:
    """Public functional form for inclusive budget-frontier generation."""
    return optimizer.pareto_frontier(k_min, k_max, coverage_target, time_limit_seconds)


def write_frontier_csv(results: Iterable[OptimizationResult], output_csv: str | Path) -> Path:
    """Write one row per selected van, preserving zero-van solutions as summaries."""

    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ("solution_id", "budget", "radius_km", "mobile_van_count", "covered_clients", "target_clients", "total_clients", "healthcare_covered_clients", "solver_status", "site_id", "site_name", "longitude", "latitude", "amenity", "parking", "address", "row_type")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            common = {"solution_id": result.solution_id, "budget": result.budget, "radius_km": f"{result.radius_km:.9f}", "mobile_van_count": len(result.selected_sites), "covered_clients": result.covered_clients, "target_clients": result.target_clients, "total_clients": result.total_clients, "healthcare_covered_clients": result.healthcare_covered_clients, "solver_status": result.solver_status}
            sites = result.selected_sites or (None,)
            for site in sites:
                metadata = site.metadata if site else {}
                writer.writerow({**common, "site_id": site.location_id if site else "", "site_name": site.name if site else "", "longitude": site.longitude if site else "", "latitude": site.latitude if site else "", "amenity": metadata.get("amenity", "") if metadata else "", "parking": metadata.get("parking", "") if metadata else "", "address": metadata.get("address", "") if metadata else "", "row_type": "mobile_van" if site else "summary"})
    return destination


def run_optimizer(*, county: str, state: str, trip_legs_csv: str | Path, poi_csv: str | Path, output_csv: str | Path, data_dir: str | Path = "data", k_min: int = 1, k_max: int = 10, coverage_target: float = 1.0, time_limit_seconds: int | None = None, max_distance_pairs: int = DEFAULT_MAX_DISTANCE_PAIRS, cluster_radius_km: float = DEFAULT_CLUSTER_RADIUS_KM) -> tuple[Path, Path, Path]:
    """Download/reuse facility inventories, solve the frontier, and write it."""
    from vaxim.preprocessing.data_downloader import DatasetDownloader

    print(f"Preparing mobile-van optimization for {county}, {state}.")
    print("Downloading or reusing OSM parking candidates...")
    downloader = DatasetDownloader(data_dir)
    parking_csv = downloader.download_osm_parking_locations(county=county, state=state)
    print(f"Parking candidates ready: {parking_csv}")
    print("Downloading or reusing existing OSM healthcare locations...")
    healthcare_csv = downloader.download_osm_healthcare_locations(county=county, state=state)
    print(f"Healthcare locations ready: {healthcare_csv}")
    print("Loading mobility records and preparing cached distance matrices...")
    optimizer = MobileVaccinationOptimizer.from_csv(trip_legs_csv, poi_csv, parking_csv, healthcare_csv, verbose=True, max_distance_pairs=max_distance_pairs, cluster_radius_km=cluster_radius_km)
    print("Searching the mobile-van Pareto frontier...")
    results = optimizer.pareto_frontier(k_min, k_max, coverage_target, time_limit_seconds)
    print("Writing frontier CSV...")
    write_frontier_csv(results, output_csv)
    print(f"Frontier CSV written: {output_csv}")
    return Path(output_csv), parking_csv, healthcare_csv


def optimize_vaccination(*_args: object, **_kwargs: object) -> list[object]:
    """Explain that campaign routing is distinct from mobility ClientCover.

    This maintains import compatibility with the optional conversational
    workflow while preventing it from silently substituting a route plan for
    the county-scale placement model implemented here.
    """

    raise OptimizationError(
        "The campaign-inventory route optimizer is not installed. "
        "Run `python -m vaxim.deployment.optimizer` for mobility-based mobile-van placement."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Find mobile vaccination-van parking sites from weekly Vaxim mobility.")
    parser.add_argument("--county", required=True); parser.add_argument("--state", required=True)
    parser.add_argument("--trip-legs", required=True); parser.add_argument("--pois", required=True)
    parser.add_argument("--output", required=True); parser.add_argument("--data-dir", default="data")
    parser.add_argument("--k-min", type=int, default=1); parser.add_argument("--k-max", type=int, default=10)
    parser.add_argument("--coverage-target", type=float, default=1.0); parser.add_argument("--time-limit-seconds", type=int)
    parser.add_argument("--max-distance-pairs", type=int, default=DEFAULT_MAX_DISTANCE_PAIRS, help="cluster activity locations only above this pair-count threshold")
    parser.add_argument("--cluster-radius-km", type=float, default=DEFAULT_CLUSTER_RADIUS_KM, help="greedy activity-location clustering radius when the threshold is exceeded")
    args = parser.parse_args()
    output, parking, healthcare = run_optimizer(county=args.county, state=args.state, trip_legs_csv=args.trip_legs, poi_csv=args.pois, output_csv=args.output, data_dir=args.data_dir, k_min=args.k_min, k_max=args.k_max, coverage_target=args.coverage_target, time_limit_seconds=args.time_limit_seconds, max_distance_pairs=args.max_distance_pairs, cluster_radius_km=args.cluster_radius_km)
    print(f"Parking candidates: {parking}")
    print(f"Existing healthcare locations: {healthcare}")
    print(f"Pareto frontier: {output}")


if __name__ == "__main__":
    main()
