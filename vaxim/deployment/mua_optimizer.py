"""Home-based placement of MUA/P-reserved mobile vaccination vans.

Unlike the routine fleet, this optimizer deliberately does not use trip-chain
POIs. It compresses MUA-resident homes into weighted geographic cells, chooses
the highest-population cells, and snaps their centroids to real MUA/P parking.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict, deque
from pathlib import Path

from vaxim.deployment.optimizer import (
    DEFAULT_HEALTHCARE_EXCLUSION_KM, Location, OptimizationError,
    _point_in_geojson, exclude_parking_near_healthcare, geodesic_distance_km,
    load_healthcare_locations, load_parking_locations,
)
from vaxim.preprocessing.data_downloader import DatasetDownloader

from vaxim.progress import report_progress


DEFAULT_HOME_CLUSTER_KM = 0.5
DEFAULT_HEALTHCARE_SERVICE_KM = 5.0
# Hinds County's legal non-healthcare-adjacent parking is up to 7.24 km from
# some residual demand cells.  Eight kilometres prevents the prior 20 km
# cross-region snap while retaining a feasible five-van fleet.
MAX_MUA_CENTROID_SNAP_KM = 8.0
_MUA_GEOMETRY_CACHE: dict[tuple[str, int, int], tuple[tuple[object, tuple[float, float, float, float]], ...]] = {}
_MUA_PARKING_CACHE: dict[tuple[tuple[str, int, int], tuple[str, int, int]], tuple[tuple[Location, ...], int]] = {}


class MuaPlacementInfeasibility(OptimizationError):
    """An MUA request that cannot be filled with the available parking sites."""

    def __init__(self, *, requested_vans: int, feasible_sites: tuple[Location, ...], reason: str, min_van_separation_km: float):
        self.requested_vans = requested_vans
        self.feasible_sites = feasible_sites
        self.maximum_feasible_vans = len(feasible_sites)
        self.reason = reason
        super().__init__(
            f"Only {self.maximum_feasible_vans} MUA clusters can be matched to distinct feasible parking sites within "
            f"{MAX_MUA_CENTROID_SNAP_KM:g} km in the same MUA/P region and at least "
            f"{min_van_separation_km:g} km from another MUA van; {requested_vans} vans were requested"
        )


class NoAdditionalMuaPlacementNeeded(OptimizationError):
    """Existing healthcare already meets the configured MUA/P access rule."""

    def __init__(self, *, total_residents: int, service_km: float):
        self.total_residents = total_residents
        self.service_km = service_km
        super().__init__(
            f"All {total_residents:,} MUA residents are within {service_km:g} km of existing healthcare; "
            "no additional MUA van placement is needed"
        )


def _print_progress(label: str, current: int, total: int, *, last: int = -1) -> int:
    """Render a compact progress bar and return the last displayed percentage."""
    percent = int(100 * current / total) if total else 100
    if report_progress(label, current, total):
        return percent
    if percent == last and current != total:
        return last
    width = 28
    filled = round(width * percent / 100)
    print(f"\r{label}: [{'#' * filled}{'-' * (width - filled)}] {current:,}/{total:,} ({percent}%)", end="", flush=True)
    if current == total:
        print(flush=True)
    return percent


def _distance(left: Location, right: Location) -> float:
    return geodesic_distance_km(left.longitude, left.latitude, right.longitude, right.latitude)


def _file_cache_key(path: str | Path) -> tuple[str, int, int]:
    """Return an invalidation key for source data used in an in-process cache."""
    source = Path(path).resolve()
    status = source.stat()
    return str(source), status.st_mtime_ns, status.st_size


def _geometry_bounds(geometry: object) -> tuple[float, float, float, float] | None:
    """Return ``(min_lon, min_lat, max_lon, max_lat)`` for Polygon-like GeoJSON."""
    if not isinstance(geometry, dict):
        return None
    coordinates = geometry.get("coordinates")
    points: list[tuple[float, float]] = []

    def visit(value: object) -> None:
        if not isinstance(value, list) or not value:
            return
        if isinstance(value[0], (int, float)):
            if len(value) >= 2 and isinstance(value[1], (int, float)):
                points.append((float(value[0]), float(value[1])))
            return
        for child in value:
            visit(child)

    visit(coordinates)
    if not points:
        return None
    longitudes, latitudes = zip(*points)
    return min(longitudes), min(latitudes), max(longitudes), max(latitudes)


def _point_in_bounds(longitude: float, latitude: float, bounds: tuple[float, float, float, float]) -> bool:
    min_longitude, min_latitude, max_longitude, max_latitude = bounds
    return min_longitude <= longitude <= max_longitude and min_latitude <= latitude <= max_latitude


def _load_mua_geometries(mua_path: str | Path) -> tuple[tuple[tuple[object, tuple[float, float, float, float]], ...], tuple[str, int, int], bool]:
    """Load and cache MUA geometries with bounding boxes for fast screening."""
    key = _file_cache_key(mua_path)
    cached = _MUA_GEOMETRY_CACHE.get(key)
    if cached is not None:
        return cached, key, True
    with Path(mua_path).open(encoding="utf-8") as handle:
        features = json.load(handle).get("features", [])
    geometries = tuple(
        (geometry, bounds)
        for feature in features if isinstance(feature, dict)
        for geometry in (feature.get("geometry"),)
        for bounds in (_geometry_bounds(geometry),)
        if bounds is not None
    )
    _MUA_GEOMETRY_CACHE.clear()
    _MUA_GEOMETRY_CACHE[key] = geometries
    return geometries, key, False


def _load_eligible_mua_parking(mua_path: str | Path, parking_path: str | Path) -> tuple[tuple[Location, ...], int, bool]:
    """Load MUA-contained parking once, screening polygon bounds before exact tests."""
    geometries, mua_key, _geometry_cached = _load_mua_geometries(mua_path)
    parking_key = _file_cache_key(parking_path)
    cache_key = mua_key, parking_key
    cached = _MUA_PARKING_CACHE.get(cache_key)
    if cached is not None:
        eligible, source_count = cached
        return eligible, source_count, True
    all_parking = tuple(load_parking_locations(parking_path).values())
    eligible: list[Location] = []
    for site in all_parking:
        if any(
            _point_in_bounds(site.longitude, site.latitude, bounds)
            and _point_in_geojson(site.longitude, site.latitude, geometry)
            for geometry, bounds in geometries
        ):
            eligible.append(site)
    eligible_sites = tuple(eligible)
    _MUA_PARKING_CACHE.clear()
    _MUA_PARKING_CACHE[cache_key] = eligible_sites, len(all_parking)
    return eligible_sites, len(all_parking), False


def _load_weighted_mua_homes(population_csv: str | Path, geometries: tuple[tuple[object, tuple[float, float, float, float]], ...], *, progress_label: str | None = None) -> dict[str, tuple[Location, int]]:
    """Aggregate residents by home coordinate and retain only exact MUA/P homes."""
    source = Path(population_csv)
    if not source.is_file():
        raise FileNotFoundError(f"Population CSV was not found: {source}")
    homes: dict[tuple[float, float], int] = defaultdict(int)
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"home_longitude", "home_latitude"}
        if missing := required - set(reader.fieldnames or ()):
            raise OptimizationError(f"Population CSV is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                longitude, latitude = float(row["home_longitude"]), float(row["home_latitude"])
            except (TypeError, ValueError):
                continue
            homes[longitude, latitude] += 1
    result: dict[str, tuple[Location, int]] = {}
    last = -1
    for index, ((longitude, latitude), residents) in enumerate(homes.items(), 1):
        if any(
            _point_in_bounds(longitude, latitude, bounds)
            and _point_in_geojson(longitude, latitude, geometry)
            for geometry, bounds in geometries
        ):
            location_id = f"home:{index}"
            result[location_id] = Location(location_id, longitude, latitude), residents
        if progress_label:
            last = _print_progress(progress_label, index, len(homes), last=last)
    return result


def _homes_outside_healthcare_service(
    homes: dict[str, tuple[Location, int]],
    healthcare: tuple[Location, ...],
    *,
    service_km: float = DEFAULT_HEALTHCARE_SERVICE_KM,
) -> tuple[dict[str, tuple[Location, int]], int]:
    """Return MUA homes needing added access and the resident count already served."""

    if service_km < 0:
        raise ValueError("service_km must be non-negative")
    if not healthcare:
        return dict(homes), 0
    residual: dict[str, tuple[Location, int]] = {}
    served_residents = 0
    for home_id, (home, residents) in homes.items():
        if any(_distance(home, facility) <= service_km + 1e-9 for facility in healthcare):
            served_residents += residents
        else:
            residual[home_id] = home, residents
    return residual, served_residents


def _cluster_mua_homes(homes: dict[str, tuple[Location, int]], *, cell_size_km: float = DEFAULT_HOME_CLUSTER_KM) -> tuple[tuple[Location, int], ...]:
    """Collapse nearby homes into weighted cells represented by their centroids."""
    if cell_size_km <= 0:
        raise ValueError("cell_size_km must be positive")
    if not homes:
        return ()
    reference_latitude = sum(home.latitude for home, _residents in homes.values()) / len(homes)
    longitude_scale = max(110.57 * math.cos(math.radians(reference_latitude)), 0.01)
    cells: dict[tuple[int, int], list[tuple[Location, int]]] = defaultdict(list)
    for home, residents in homes.values():
        key = (math.floor(home.latitude * 110.57 / cell_size_km), math.floor(home.longitude * longitude_scale / cell_size_km))
        cells[key].append((home, residents))
    clusters: list[tuple[Location, int]] = []
    for index, members in enumerate((members for _key, members in sorted(cells.items())), 1):
        residents = sum(weight for _member, weight in members)
        mean_longitude = sum(member.longitude * weight for member, weight in members) / residents
        mean_latitude = sum(member.latitude * weight for member, weight in members) / residents
        clusters.append((Location(f"mua_cluster:{index}", mean_longitude, mean_latitude), residents))
    return tuple(clusters)


def _largest_demand_clusters(clusters: tuple[tuple[Location, int], ...], budget: int) -> tuple[tuple[Location, int], ...]:
    """Return the ``budget`` most-populous MUA home cells deterministically."""
    if budget < 1:
        raise ValueError("budget must be at least one")
    return tuple(sorted(clusters, key=lambda cluster: (-cluster[1], cluster[0].location_id))[:budget])


def _containing_geometry_indices(location: Location, geometries: tuple[tuple[object, tuple[float, float, float, float]], ...]) -> frozenset[int]:
    """Return the MUA/P polygon indexes containing a location."""

    return frozenset(
        index for index, (geometry, bounds) in enumerate(geometries)
        if _point_in_bounds(location.longitude, location.latitude, bounds)
        and _point_in_geojson(location.longitude, location.latitude, geometry)
    )


def _maximum_bipartite_matching(candidates: tuple[tuple[int, ...], ...], parking_count: int) -> tuple[tuple[int, int], ...]:
    """Return a maximum one-to-one matching of clusters to parking indexes.

    The deterministic augmenting-path algorithm is only used as a fallback
    after the density-first greedy placement cannot fill a requested budget.
    It prevents an early cluster from consuming the only parking site that a
    later cluster can use.
    """

    cluster_to_parking = [-1] * len(candidates)
    parking_to_cluster = [-1] * parking_count
    distance = [-1] * len(candidates)

    def find_shortest_augmenting_paths() -> bool:
        queue: deque[int] = deque()
        found = False
        for cluster_index, parking_index in enumerate(cluster_to_parking):
            if parking_index == -1:
                distance[cluster_index] = 0
                queue.append(cluster_index)
            else:
                distance[cluster_index] = -1
        while queue:
            cluster_index = queue.popleft()
            for parking_index in candidates[cluster_index]:
                assigned_cluster = parking_to_cluster[parking_index]
                if assigned_cluster == -1:
                    found = True
                elif distance[assigned_cluster] == -1:
                    distance[assigned_cluster] = distance[cluster_index] + 1
                    queue.append(assigned_cluster)
        return found

    def augment_shortest_path(cluster_index: int) -> bool:
        for parking_index in candidates[cluster_index]:
            assigned_cluster = parking_to_cluster[parking_index]
            if assigned_cluster == -1 or (
                distance[assigned_cluster] == distance[cluster_index] + 1
                and augment_shortest_path(assigned_cluster)
            ):
                cluster_to_parking[cluster_index] = parking_index
                parking_to_cluster[parking_index] = cluster_index
                return True
        distance[cluster_index] = -1
        return False

    while find_shortest_augmenting_paths():
        for cluster_index, parking_index in enumerate(cluster_to_parking):
            if parking_index == -1:
                augment_shortest_path(cluster_index)
    return tuple(
        (cluster_index, parking_index)
        for parking_index, cluster_index in enumerate(parking_to_cluster)
        if cluster_index != -1
    )


def _select_and_snap_mua_clusters(
    clusters: tuple[tuple[Location, int], ...],
    budget: int,
    parking: tuple[Location, ...],
    geometries: tuple[tuple[object, tuple[float, float, float, float]], ...],
    *,
    min_van_separation_km: float,
) -> tuple[tuple[Location, ...], int]:
    """Snap the largest feasible clusters to nearby parking in the same MUA/P area."""

    if min_van_separation_km < 0:
        raise ValueError("min_van_separation_km must be non-negative")
    ordered_clusters = tuple(sorted(clusters, key=lambda item: (-item[1], item[0].location_id)))
    remaining = set(range(len(parking)))
    parking_geometries = tuple(_containing_geometry_indices(site, geometries) for site in parking)
    candidates_by_cluster = tuple(
        tuple(sorted(
            (index for index, site in enumerate(parking)
            if _containing_geometry_indices(centre, geometries) & parking_geometries[index]
            and _distance(centre, site) <= MAX_MUA_CENTROID_SNAP_KM + 1e-9),
            key=lambda index: (_distance(centre, parking[index]), parking[index].location_id),
        ))
        for centre, _weight in ordered_clusters
    )
    selected: list[Location] = []
    skipped = 0
    for cluster_index, (centre, _weight) in enumerate(ordered_clusters):
        feasible = [
            candidate for candidate in candidates_by_cluster[cluster_index]
            if candidate in remaining
            and all(_distance(parking[candidate], selected_site) >= min_van_separation_km - 1e-9 for selected_site in selected)
        ]
        if not feasible:
            skipped += 1
            continue
        index = min(feasible, key=lambda candidate: (_distance(centre, parking[candidate]), parking[candidate].location_id))
        selected.append(parking[index])
        remaining.remove(index)
        if len(selected) == budget:
            return tuple(selected), skipped
    if len(selected) < budget:
        # Parking-to-cluster matching exactly models the constraints above when
        # separation is disabled.  With a positive separation distance, site
        # conflicts make this a different (non-bipartite) feasibility problem,
        # so retain the existing hard-constraint behavior.
        if min_van_separation_km == 0:
            matching = _maximum_bipartite_matching(candidates_by_cluster, len(parking))
            if len(matching) >= budget:
                selected_indexes = dict(matching)
                return tuple(parking[selected_indexes[index]] for index in sorted(selected_indexes)[:budget]), 0
            matched_indexes = dict(matching)
            feasible_sites = tuple(parking[matched_indexes[index]] for index in sorted(matched_indexes))
        else:
            feasible_sites = tuple(selected)
        raise MuaPlacementInfeasibility(
            requested_vans=budget,
            feasible_sites=feasible_sites,
            reason="INSUFFICIENT_MUA_PARKING_MATCHES",
            min_van_separation_km=min_van_separation_km,
        )
    return tuple(selected), skipped


def _access_radius_and_coverage(homes: dict[str, tuple[Location, int]], sites: tuple[Location, ...], healthcare: tuple[Location, ...], coverage_target: float, *, progress_label: str | None = None) -> tuple[float, int]:
    """Validate selected sites against all original homes and return the target percentile radius."""
    if not 0 < coverage_target <= 1:
        raise ValueError("coverage_target must be in (0, 1]")
    facilities = (*sites, *healthcare)
    if not facilities:
        raise OptimizationError("At least one MUA van or healthcare site is required to evaluate home access")
    distances: list[tuple[float, int]] = []
    last = -1
    for index, (home, residents) in enumerate(homes.values(), 1):
        distances.append((min(_distance(home, facility) for facility in facilities), residents))
        if progress_label:
            last = _print_progress(f"{progress_label} validation", index, len(homes), last=last)
    distances.sort(key=lambda item: item[0])
    target = math.ceil(sum(residents for _distance_km, residents in distances) * coverage_target)
    covered, radius = 0, 0.0
    for distance, residents in distances:
        covered += residents
        radius = distance
        if covered >= target:
            break
    return radius, sum(residents for distance, residents in distances if distance <= radius + 1e-9)


def optimize_mua_frontier(*, county: str, state: str, population_csv: str | Path, output_csv: str | Path, k_min: int = 1, k_max: int = 6, coverage_target: float = .95, data_dir: str | Path = "data", time_limit_seconds: int | None = None, min_van_separation_km: float = 0.0, allow_underfilled: bool = False) -> Path:
    """Create independent density-based MUA solutions for every van budget.

    ``time_limit_seconds`` remains for CLI compatibility; this deterministic
    density heuristic has no external solver time limit.
    """
    if k_min < 1 or k_max < k_min:
        raise ValueError("Require 1 <= k_min <= k_max")
    if min_van_separation_km < 0:
        raise ValueError("min_van_separation_km must be non-negative")
    print(f"Preparing clustered MUA home-access optimization for {county}, {state}.")
    downloader = DatasetDownloader(data_dir)
    print("Loading HRSA MUA/P polygons and eligible parking candidates...")
    mua = downloader.download_hrsa_mua_polygons(county=county, state=state)
    geometries, _mua_cache_key, _geometries_cached = _load_mua_geometries(mua)
    parking_csv = downloader.download_osm_parking_locations(county=county, state=state)
    parking, parking_source_count, parking_cached = _load_eligible_mua_parking(mua, parking_csv)
    if not parking:
        raise OptimizationError(
            "No parking candidates fall within the downloaded MUA/P polygons"
        )
    healthcare = tuple(load_healthcare_locations(downloader.download_osm_healthcare_locations(county=county, state=state)).values())
    parking_before_healthcare = len(parking)
    parking = tuple(exclude_parking_near_healthcare(
        {site.location_id: site for site in parking},
        {site.location_id: site for site in healthcare},
    ).values())
    if not parking:
        raise OptimizationError("No MUA/P parking candidates remain after excluding sites near existing healthcare")
    print(
        f"Eligible MUA/P parking: {len(parking):,}/{parking_source_count:,} "
        f"after excluding {parking_before_healthcare - len(parking):,} within "
        f"{DEFAULT_HEALTHCARE_EXCLUSION_KM:g} km of healthcare"
        + (" (base parking reused from cache)." if parking_cached else ".")
    )
    print("Aggregating synthetic agents by home and filtering home locations to HRSA MUA/P regions...")
    homes = _load_weighted_mua_homes(population_csv, geometries, progress_label="Screening unique MUA homes")
    if not homes:
        raise OptimizationError("No synthetic homes fall within the downloaded HRSA MUA/P polygons")
    total_residents = sum(residents for _home, residents in homes.values())
    residual_homes, healthcare_served_residents = _homes_outside_healthcare_service(homes, healthcare)
    if not residual_homes:
        raise NoAdditionalMuaPlacementNeeded(
            total_residents=total_residents,
            service_km=DEFAULT_HEALTHCARE_SERVICE_KM,
        )
    residual_residents = total_residents - healthcare_served_residents
    print(
        f"Existing healthcare already serves {healthcare_served_residents:,}/{total_residents:,} MUA residents within "
        f"{DEFAULT_HEALTHCARE_SERVICE_KM:g} km. Clustering the remaining {residual_residents:,} residents "
        f"across {len(residual_homes):,} unique homes into {DEFAULT_HOME_CLUSTER_KM:g} km cells..."
    )
    clusters = _cluster_mua_homes(residual_homes)
    print(f"Prepared {len(clusters):,} weighted MUA home clusters and {len(parking):,} eligible parking candidates.")
    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ("solution_id", "budget", "requested_mobile_van_count", "mobile_van_count", "allocation_status", "infeasibility_reason", "radius_km", "mua_covered_residents", "mua_target_residents", "mua_total_residents", "mua_existing_healthcare_served_residents", "mua_residual_residents", "solver_status", "site_id", "longitude", "latitude")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for budget in range(k_min, k_max + 1):
            label = f"MUA k={budget}"
            print(f"{label}: selecting the {budget} largest feasible MUA home clusters...")
            print(f"{label}: snapping centroids to unused parking within {MAX_MUA_CENTROID_SNAP_KM:g} km in the same MUA/P region and at least {min_van_separation_km:g} km from another MUA van...")
            try:
                sites, skipped_clusters = _select_and_snap_mua_clusters(clusters, budget, parking, geometries, min_van_separation_km=min_van_separation_km)
                allocation_status, infeasibility_reason = "FULL", ""
            except MuaPlacementInfeasibility as exc:
                if not allow_underfilled:
                    raise
                sites, skipped_clusters = exc.feasible_sites, 0
                allocation_status, infeasibility_reason = "UNDERFILLED_MUA", exc.reason
                print(f"{label}: underfilled request; deploying {len(sites)}/{budget} feasible MUA vans ({exc.reason}).")
            if skipped_clusters:
                print(f"{label}: skipped {skipped_clusters:,} denser cluster(s) with no nearby same-region parking.")
            print(f"{label}: validating access for every original MUA home...")
            radius, covered = _access_radius_and_coverage(homes, sites, healthcare, coverage_target, progress_label=label)
            common = {"solution_id": f"mua_k{budget}_r{radius:.6f}", "budget": budget, "requested_mobile_van_count": budget, "mobile_van_count": len(sites), "allocation_status": allocation_status, "infeasibility_reason": infeasibility_reason, "radius_km": radius, "mua_covered_residents": covered, "mua_target_residents": math.ceil(total_residents * coverage_target), "mua_total_residents": total_residents, "mua_existing_healthcare_served_residents": healthcare_served_residents, "mua_residual_residents": residual_residents, "solver_status": "DENSITY_CLUSTERS"}
            for site in sites:
                writer.writerow({**common, "site_id": site.location_id, "longitude": site.longitude, "latitude": site.latitude})
            if not sites:
                writer.writerow({**common, "site_id": "", "longitude": "", "latitude": ""})
            print(f"{label} complete: {len(sites)} MUA vans reach {covered:,}/{total_residents:,} residents within {radius:.3f} km.")
    return destination


def main() -> None:
    p = argparse.ArgumentParser(description="Place dedicated MUA/P mobile vans from clustered resident homes.")
    p.add_argument("--county", required=True); p.add_argument("--state", required=True); p.add_argument("--population", required=True); p.add_argument("--output", required=True)
    p.add_argument("--k-min", type=int, default=1); p.add_argument("--k-max", type=int, default=6); p.add_argument("--coverage-target", type=float, default=.95); p.add_argument("--data-dir", default="data"); p.add_argument("--time-limit-seconds", type=int); p.add_argument("--min-van-separation-km", type=float, default=0.0, help="minimum distance between selected MUA vans; 0 disables separation"); p.add_argument("--allow-underfilled", action="store_true", help="write the maximum feasible placement when a requested MUA budget cannot be filled")
    a = p.parse_args()
    print(optimize_mua_frontier(county=a.county, state=a.state, population_csv=a.population, output_csv=a.output, k_min=a.k_min, k_max=a.k_max, coverage_target=a.coverage_target, data_dir=a.data_dir, time_limit_seconds=a.time_limit_seconds, min_van_separation_km=a.min_van_separation_km, allow_underfilled=a.allow_underfilled))


if __name__ == "__main__": main()
