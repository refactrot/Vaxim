"""Mobile vaccination-clinic placement using the ClientCover formulation.

The implementation follows Li et al. (AAMAS 2022): an agent is covered when
at least one of the activity locations they visit is within a chosen radius of
either an existing healthcare facility or a selected mobile-van parking site.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
from array import array
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from vaxim.progress import report_progress


EARTH_RADIUS_KM = 6371.0088
_COORDINATE_FIELDS = ("longitude", "latitude")
DEFAULT_MAX_DISTANCE_PAIRS = 10_000_000
DEFAULT_CLUSTER_RADIUS_KM = 0.25
DEFAULT_HEALTHCARE_EXCLUSION_KM = 1.0
DEFAULT_MIN_VAN_SEPARATION_KM = 0.0
RADIUS_SEARCH_TOLERANCE_KM = 0.001
# Fixed internal geography for the routine-equity refinement.  This is not a
# user-facing tuning parameter: it provides a stable definition of "local".
LOCAL_EQUITY_CELL_KM = 5.0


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


@dataclass(frozen=True)
class EpsilonTriangleProfile:
    """One fixed policy point in the coverage/desert/resources triangle."""

    profile_id: str
    coverage_weight: float
    desert_weight: float
    resource_weight: float


EPSILON_TRIANGLE_PROFILES = (
    EpsilonTriangleProfile("triangle_01", 1.0, 0.0, 0.0),
    EpsilonTriangleProfile("triangle_02", 2 / 3, 1 / 3, 0.0),
    EpsilonTriangleProfile("triangle_03", 2 / 3, 0.0, 1 / 3),
    EpsilonTriangleProfile("triangle_04", 1 / 3, 2 / 3, 0.0),
    EpsilonTriangleProfile("triangle_05", 1 / 3, 1 / 3, 1 / 3),
    EpsilonTriangleProfile("triangle_06", 1 / 3, 0.0, 2 / 3),
    EpsilonTriangleProfile("triangle_07", 0.0, 1.0, 0.0),
    EpsilonTriangleProfile("triangle_08", 0.0, 2 / 3, 1 / 3),
    EpsilonTriangleProfile("triangle_09", 0.0, 1 / 3, 2 / 3),
    EpsilonTriangleProfile("triangle_10", 0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class EpsilonTriangleResult:
    """Outcome of one ε-constraint triangle profile."""

    profile: EpsilonTriangleProfile
    coverage_target: float
    desert_coverage_target: float
    fleet_cap: int
    result: OptimizationResult | None
    desert_covered_clients: int = 0
    desert_total_clients: int = 0
    infeasibility_reason: str = ""
    duplicate_of: str = ""

    @property
    def solution_id(self) -> str:
        return self.profile.profile_id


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


def load_healthcare_locations(
    path: str | Path,
    *,
    include_limited_access: bool = False,
) -> dict[str, Location]:
    """Load healthcare, optionally retaining school-based limited-access sites."""

    locations = _read_locations(path, id_field="source_id", label="healthcare", allow_empty=True)
    if include_limited_access:
        return locations
    return {
        location_id: location
        for location_id, location in locations.items()
        if (location.metadata or {}).get("general_public", "true").casefold() != "false"
    }


def exclude_parking_near_healthcare(
    parking_sites: Mapping[str, Location],
    healthcare_sites: Mapping[str, Location],
    *,
    exclusion_km: float = DEFAULT_HEALTHCARE_EXCLUSION_KM,
) -> dict[str, Location]:
    """Retain parking candidates outside the existing-healthcare buffer."""

    if exclusion_km < 0:
        raise ValueError("exclusion_km must be non-negative")
    if not healthcare_sites or exclusion_km == 0:
        return dict(parking_sites)
    healthcare = tuple(healthcare_sites.values())
    return {
        site_id: site
        for site_id, site in parking_sites.items()
        if all(
            geodesic_distance_km(site.longitude, site.latitude, facility.longitude, facility.latitude)
            > exclusion_km + 1e-9
            for facility in healthcare
        )
    }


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


def _point_in_ring(longitude: float, latitude: float, ring: list[object]) -> bool:
    inside = False
    for left, right in zip(ring, ring[1:] + ring[:1]):
        try:
            x1, y1 = float(left[0]), float(left[1]); x2, y2 = float(right[0]), float(right[1])
        except (TypeError, ValueError, IndexError):
            continue
        if (y1 > latitude) != (y2 > latitude) and longitude < (x2 - x1) * (latitude - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def _point_in_geojson(longitude: float, latitude: float, geometry: object) -> bool:
    if not isinstance(geometry, dict): return False
    coordinates = geometry.get("coordinates")
    polygons = [coordinates] if geometry.get("type") == "Polygon" else coordinates if geometry.get("type") == "MultiPolygon" else []
    for polygon in polygons or []:
        if isinstance(polygon, list) and polygon and _point_in_ring(longitude, latitude, polygon[0]) and not any(_point_in_ring(longitude, latitude, hole) for hole in polygon[1:]):
            return True
    return False


def load_mua_resident_homes(population_csv: str | Path, mua_geojson: str | Path, client_ids: Iterable[str], *, progress_label: str | None = None) -> dict[str, Location]:
    """Return optimizer clients whose synthetic homes fall in an HRSA MUA/P polygon."""
    with Path(mua_geojson).open(encoding="utf-8") as handle:
        features = json.load(handle).get("features", [])
    geometries = [feature.get("geometry") for feature in features if isinstance(feature, dict)]
    wanted, homes = set(client_ids), {}
    with Path(population_csv).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"agent_id", "home_longitude", "home_latitude"}
        if missing := required - set(reader.fieldnames or ()):
            raise OptimizationError(f"Population CSV is missing columns: {', '.join(sorted(missing))}")
        last, processed = -1, 0
        for row in reader:
            client = (row.get("agent_id") or "").strip()
            if client not in wanted: continue
            processed += 1
            try: longitude, latitude = float(row["home_longitude"]), float(row["home_latitude"])
            except (TypeError, ValueError): continue
            if any(_point_in_geojson(longitude, latitude, geometry) for geometry in geometries):
                homes[client] = Location(f"home:{client}", longitude, latitude)
            if progress_label:
                last = _print_progress(progress_label, processed, len(wanted), last=last)
    return homes


def _print_progress(label: str, current: int, total: int, *, last: int = -1) -> int:
    """Render a compact progress bar and return the displayed percentage."""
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


class SpatialFacilityIndex:
    """Uniform-grid index for exact-radius queries over county-scale points."""

    def __init__(self, locations: Iterable[Location], *, cell_size_km: float = 1.0):
        self.locations = tuple(locations)
        self.cell_size_km = cell_size_km
        self.reference_latitude = sum(location.latitude for location in self.locations) / len(self.locations) if self.locations else 0.0
        self._longitude_scale = max(111.32 * math.cos(math.radians(self.reference_latitude)), 0.01)
        self._grid: dict[tuple[int, int], list[int]] = defaultdict(list)
        for index, location in enumerate(self.locations):
            self._grid[self._cell(location)].append(index)

    def _project(self, longitude: float, latitude: float) -> tuple[float, float]:
        return longitude * self._longitude_scale, latitude * 110.57

    def _cell(self, location: Location) -> tuple[int, int]:
        x, y = self._project(location.longitude, location.latitude)
        return math.floor(x / self.cell_size_km), math.floor(y / self.cell_size_km)

    def query_indices(self, location: Location, radius_km: float) -> list[int]:
        """Return facility indexes that are exactly within ``radius_km``."""
        if not self.locations:
            return []
        cell_x, cell_y = self._cell(location)
        span = math.ceil(radius_km / self.cell_size_km) + 1
        matches: list[int] = []
        for x in range(cell_x - span, cell_x + span + 1):
            for y in range(cell_y - span, cell_y + span + 1):
                for index in self._grid.get((x, y), ()):
                    candidate = self.locations[index]
                    if geodesic_distance_km(location.longitude, location.latitude, candidate.longitude, candidate.latitude) <= radius_km + 1e-9:
                        matches.append(index)
        return matches


class MobileVaccinationOptimizer:
    """Cached ClientCover model for one county's mobility and facility data."""

    def __init__(self, client_activities: Mapping[str, frozenset[str]], poi_locations: Mapping[str, Location], parking_sites: Mapping[str, Location], healthcare_sites: Mapping[str, Location], *, verbose: bool = False, max_distance_pairs: int = DEFAULT_MAX_DISTANCE_PAIRS, cluster_radius_km: float = DEFAULT_CLUSTER_RADIUS_KM, enable_clustering: bool = True, min_van_separation_km: float = DEFAULT_MIN_VAN_SEPARATION_KM):
        if not parking_sites:
            raise OptimizationError("At least one candidate parking location is required")
        self.verbose = verbose
        # Radius searches call the set-cover solver repeatedly.  Keep their
        # detailed solver diagnostics out of the terminal so each budget can
        # be represented by one stable progress bar.
        self._search_in_progress = False
        if max_distance_pairs < 1:
            raise ValueError("max_distance_pairs must be at least 1")
        if min_van_separation_km < 0:
            raise ValueError("min_van_separation_km must be non-negative")
        self.min_van_separation_km = min_van_separation_km
        # Coverage at a given radius is immutable for the lifetime of this
        # optimizer.  The radius search and local-equity refinement frequently
        # request the same threshold, so retain the exact sets instead of
        # rebuilding them from the distance matrix.
        # Keep this deliberately small: a dense county-wide coverage set can
        # itself be large, so an unbounded radius cache would trade CPU time
        # for excessive memory.
        self._coverage_sets_cache: OrderedDict[float, tuple[tuple[frozenset[str], ...], frozenset[str]]] = OrderedDict()
        self.client_activities = dict(client_activities)
        self.client_ids = tuple(sorted(client_activities))
        self.poi_locations = {poi_id: poi_locations[poi_id] for pois in client_activities.values() for poi_id in pois}
        self.parking_sites = tuple(parking_sites.values())
        self.healthcare_sites = tuple(healthcare_sites.values())
        self.cluster_radius_km: float | None = None
        self.uses_spatial_index = False
        distance_pairs = len(self.poi_locations) * (len(self.parking_sites) + len(self.healthcare_sites))
        if distance_pairs > max_distance_pairs and enable_clustering:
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
                self.uses_spatial_index = True
                if self.verbose:
                    print("Post-clustering pair count remains above the matrix limit; using the spatial index and 1 m radius search.")
        if distance_pairs > max_distance_pairs and self.cluster_radius_km is None:
            self.uses_spatial_index = True
            if self.verbose and not enable_clustering:
                print("Distance-pair limit exceeded; clustering is disabled, so using the spatial index on original activity locations.")
        if self.verbose:
            print(f"Loaded {len(self.client_ids):,} clients, {len(self.poi_locations):,} visited activity locations, {len(self.parking_sites):,} parking candidates, and {len(self.healthcare_sites):,} healthcare locations.")
        if self.uses_spatial_index:
            self.parking_index = SpatialFacilityIndex(self.parking_sites)
            self.healthcare_index = SpatialFacilityIndex(self.healthcare_sites)
            self.parking_distances: dict[str, array] = {}
            self.healthcare_distances: dict[str, array] = {}
            self.dist_list: list[float] = []
        else:
            self.parking_index = None
            self.healthcare_index = None
            self.parking_distances = compute_distance_matrix(self.poi_locations, self.parking_sites, progress_label="Preparing activity-to-parking distances" if self.verbose else None)
            self.healthcare_distances = compute_distance_matrix(self.poi_locations, self.healthcare_sites, progress_label="Preparing activity-to-healthcare distances" if self.verbose else None)
            if self.verbose:
                print("Building the sorted unique radius lookup...")
            self.dist_list = build_distance_lookup(self.parking_distances, self.healthcare_distances)
            if self.verbose:
                print(f"Prepared {len(self.dist_list):,} unique radius thresholds.")

    @classmethod
    def from_csv(cls, trip_legs_csv: str | Path, poi_csv: str | Path, parking_csv: str | Path, healthcare_csv: str | Path, *, verbose: bool = False, max_distance_pairs: int = DEFAULT_MAX_DISTANCE_PAIRS, cluster_radius_km: float = DEFAULT_CLUSTER_RADIUS_KM, enable_clustering: bool = True, use_existing_healthcare: bool = True, min_van_separation_km: float = DEFAULT_MIN_VAN_SEPARATION_KM) -> "MobileVaccinationOptimizer":
        pois = load_poi_locations(poi_csv)
        healthcare = load_healthcare_locations(healthcare_csv) if use_existing_healthcare else {}
        parking = load_parking_locations(parking_csv)
        if use_existing_healthcare:
            filtered_parking = exclude_parking_near_healthcare(parking, healthcare)
            if verbose:
                print(
                    f"Excluded {len(parking) - len(filtered_parking):,}/{len(parking):,} parking candidates "
                    f"within {DEFAULT_HEALTHCARE_EXCLUSION_KM:g} km of existing healthcare."
                )
            parking = filtered_parking
        if not parking:
            raise OptimizationError("No parking candidates remain after excluding sites near existing healthcare")
        return cls(load_client_activity_locations(trip_legs_csv, pois), pois, parking, healthcare, verbose=verbose, max_distance_pairs=max_distance_pairs, cluster_radius_km=cluster_radius_km, enable_clustering=enable_clustering, min_van_separation_km=min_van_separation_km)

    def build_coverage_sets(self, radius_km: float) -> tuple[list[set[str]], set[str]]:
        """Return client sets covered by each parking site and fixed healthcare."""

        if radius_km < 0:
            raise ValueError("radius_km must be non-negative")
        cached = self._coverage_sets_cache.get(radius_km)
        if cached is not None:
            self._coverage_sets_cache.move_to_end(radius_km)
            # Preserve the established mutable return type while retaining an
            # immutable cache that callers cannot accidentally corrupt.
            return [set(client_ids) for client_ids in cached[0]], set(cached[1])
        candidate_sets = [set() for _ in self.parking_sites]
        healthcare_covered: set[str] = set()
        if self.uses_spatial_index:
            assert self.parking_index is not None and self.healthcare_index is not None
            parking_matches = {activity_id: self.parking_index.query_indices(location, radius_km) for activity_id, location in self.poi_locations.items()}
            healthcare_matches = {activity_id: bool(self.healthcare_index.query_indices(location, radius_km)) for activity_id, location in self.poi_locations.items()}
            total, last = len(self.client_activities), -1
            for client_index, (client_id, activity_ids) in enumerate(self.client_activities.items(), 1):
                client_sites: set[int] = set()
                is_healthcare_covered = False
                for activity_id in activity_ids:
                    client_sites.update(parking_matches[activity_id])
                    is_healthcare_covered = is_healthcare_covered or healthcare_matches[activity_id]
                for site_index in client_sites:
                    candidate_sets[site_index].add(client_id)
                if is_healthcare_covered:
                    healthcare_covered.add(client_id)
                if self.verbose and not self._search_in_progress:
                    last = _print_progress(f"Building spatial coverage sets at {radius_km:.3f} km", client_index, total, last=last)
            result = tuple(frozenset(client_ids) for client_ids in candidate_sets), frozenset(healthcare_covered)
            self._cache_coverage_sets(radius_km, result)
            return candidate_sets, healthcare_covered
        # Distance is determined by the activity POI and facility, not the
        # client.  Compute each activity's matching facilities once, then map
        # those matches back to clients.  This preserves the prior threshold
        # semantics while avoiding a full parking-site scan for every visit.
        parking_matches = {
            activity_id: tuple(
                site_index
                for site_index, distance in enumerate(distances)
                if distance <= radius_km + 1e-9
            )
            for activity_id, distances in self.parking_distances.items()
        }
        healthcare_matches = {
            activity_id: any(distance <= radius_km + 1e-9 for distance in distances)
            for activity_id, distances in self.healthcare_distances.items()
        }
        total, last = len(self.client_activities), -1
        for client_index, (client_id, activity_ids) in enumerate(self.client_activities.items(), 1):
            for activity_id in activity_ids:
                for site_index in parking_matches[activity_id]:
                    candidate_sets[site_index].add(client_id)
                if healthcare_matches[activity_id]:
                    healthcare_covered.add(client_id)
                    break
            if self.verbose and not self._search_in_progress:
                last = _print_progress(f"Building coverage sets at {radius_km:.3f} km", client_index, total, last=last)
        result = tuple(frozenset(client_ids) for client_ids in candidate_sets), frozenset(healthcare_covered)
        self._cache_coverage_sets(radius_km, result)
        return candidate_sets, healthcare_covered

    def _cache_coverage_sets(self, radius_km: float, result: tuple[tuple[frozenset[str], ...], frozenset[str]]) -> None:
        self._coverage_sets_cache[radius_km] = result
        self._coverage_sets_cache.move_to_end(radius_km)
        while len(self._coverage_sets_cache) > 4:
            self._coverage_sets_cache.popitem(last=False)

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
        if self.verbose and not self._search_in_progress:
            print(f"\nSolving exact set cover at radius {radius_km:.6f} km (target {coverage_target:.0%})...")
        coverage_sets, healthcare_covered = self.build_coverage_sets(radius_km)
        total_clients = len(self.client_ids)
        target_clients = math.ceil(total_clients * coverage_target)
        uncovered_ids = [client for client in self.client_ids if client not in healthcare_covered]
        # A candidate whose coverage is empty or a subset of another candidate
        # can never improve a minimum-cardinality set-cover solution. Removing
        # it preserves exactness while substantially shrinking dense instances.
        candidate_specs = [
            (site_index, covered - healthcare_covered)
            for site_index, covered in enumerate(coverage_sets)
            if covered - healthcare_covered
        ]
        # With a separation rule, a dominated candidate can be the only one
        # far enough from another selected site. Retain all nonempty options.
        if self.min_van_separation_km == 0 and len(candidate_specs) <= 2_000:
            retained: list[tuple[int, set[str]]] = []
            for site_index, covered in sorted(candidate_specs, key=lambda item: len(item[1]), reverse=True):
                if any(covered <= retained_covered for _retained_index, retained_covered in retained):
                    continue
                retained.append((site_index, covered))
            candidate_specs = retained
        if self.verbose and not self._search_in_progress:
            print(f"Set-cover presolve retained {len(candidate_specs):,}/{len(self.parking_sites):,} non-dominated parking candidates.")
        by_client: dict[str, list[int]] = defaultdict(list)
        for model_index, (_site_index, covered) in enumerate(candidate_specs):
            for client_id in covered:
                by_client[client_id].append(model_index)
        model = cp_model.CpModel()
        sites = [model.NewBoolVar(f"site_{index}") for index in range(len(candidate_specs))]
        if self.min_van_separation_km > 0:
            conflict_count = 0
            for right, (right_site_index, _right_covered) in enumerate(candidate_specs):
                right_site = self.parking_sites[right_site_index]
                for left, (left_site_index, _left_covered) in enumerate(candidate_specs[:right]):
                    left_site = self.parking_sites[left_site_index]
                    if geodesic_distance_km(
                        left_site.longitude, left_site.latitude,
                        right_site.longitude, right_site.latitude,
                    ) < self.min_van_separation_km - 1e-9:
                        model.Add(sites[left] + sites[right] <= 1)
                        conflict_count += 1
            if self.verbose and not self._search_in_progress:
                print(f"Applied {conflict_count:,} candidate conflicts for {self.min_van_separation_km:g} km minimum van separation.")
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
            if self.verbose and not self._search_in_progress:
                print(f"Set-cover status: {status_name}")
            raise OptimizationError(f"Set-cover solver returned {status_name} at radius {radius_km:.6f} km")
        selected = tuple(self.parking_sites[site_index] for model_index, (site_index, _covered) in enumerate(candidate_specs) if solver.Value(sites[model_index]))
        covered_clients = len(healthcare_covered) + sum(solver.Value(variable) for variable in covered.values())
        result = OptimizationResult(len(selected), radius_km, selected, covered_clients, target_clients, len(healthcare_covered), total_clients, status_name)
        if self.verbose and not self._search_in_progress:
            print(f"Set-cover status: {status_name}; {len(selected)} mobile vans cover {covered_clients:,}/{total_clients:,} clients ({len(healthcare_covered):,} via existing healthcare).")
        return result

    def solve_epsilon_constraints(
        self,
        radius_km: float,
        *,
        coverage_target: float,
        desert_client_ids: frozenset[str],
        desert_coverage_target: float,
        fleet_cap: int,
        time_limit_seconds: int | None = None,
    ) -> tuple[OptimizationResult, int]:
        """Minimize selected vans subject to total and MUA/P coverage floors."""

        if radius_km < 0:
            raise ValueError("radius_km must be non-negative")
        if not 0 <= coverage_target <= 1 or not 0 <= desert_coverage_target <= 1:
            raise ValueError("epsilon coverage targets must be in [0, 1]")
        if fleet_cap < 0:
            raise ValueError("fleet_cap must be non-negative")
        unknown_desert_clients = desert_client_ids - set(self.client_ids)
        if unknown_desert_clients:
            raise ValueError("desert_client_ids must be optimizer clients")
        if desert_coverage_target > 0 and not desert_client_ids:
            raise OptimizationError("Cannot require MUA/P coverage because no optimizer clients live in an MUA/P")
        try:
            from ortools.sat.python import cp_model
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise OptimizationError("OR-Tools is required; install requirements.txt") from exc

        coverage_sets, healthcare_covered = self.build_coverage_sets(radius_km)
        total_clients = len(self.client_ids)
        target_clients = math.ceil(total_clients * coverage_target)
        desert_target = math.ceil(len(desert_client_ids) * desert_coverage_target)
        uncovered_ids = [client for client in self.client_ids if client not in healthcare_covered]
        candidate_specs = [
            (site_index, covered - healthcare_covered)
            for site_index, covered in enumerate(coverage_sets)
            if covered - healthcare_covered
        ]
        # Do not remove dominated sites: proximity conflicts can make a
        # lower-coverage candidate the only compatible feasible choice.
        by_client: dict[str, list[int]] = defaultdict(list)
        for model_index, (_site_index, covered_clients) in enumerate(candidate_specs):
            for client_id in covered_clients:
                by_client[client_id].append(model_index)

        model = cp_model.CpModel()
        sites = [model.NewBoolVar(f"epsilon_site_{index}") for index in range(len(candidate_specs))]
        model.Add(sum(sites) <= fleet_cap)
        if self.min_van_separation_km > 0:
            for right, (right_site_index, _right_covered) in enumerate(candidate_specs):
                right_site = self.parking_sites[right_site_index]
                for left, (left_site_index, _left_covered) in enumerate(candidate_specs[:right]):
                    left_site = self.parking_sites[left_site_index]
                    if geodesic_distance_km(left_site.longitude, left_site.latitude, right_site.longitude, right_site.latitude) < self.min_van_separation_km - 1e-9:
                        model.Add(sites[left] + sites[right] <= 1)

        covered = {client_id: model.NewBoolVar(f"epsilon_covered_{client_id}") for client_id in uncovered_ids}
        for client_id, variable in covered.items():
            choices = by_client.get(client_id, [])
            if choices:
                model.Add(variable <= sum(sites[index] for index in choices))
            else:
                model.Add(variable == 0)
        model.Add(len(healthcare_covered) + sum(covered.values()) >= target_clients)
        healthcare_desert = len(healthcare_covered & desert_client_ids)
        model.Add(healthcare_desert + sum(covered[client_id] for client_id in desert_client_ids if client_id in covered) >= desert_target)
        model.Minimize(sum(sites))
        solver = cp_model.CpSolver()
        if time_limit_seconds:
            solver.parameters.max_time_in_seconds = time_limit_seconds
        solver.parameters.num_search_workers = 1
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise OptimizationError(f"Epsilon solver returned {solver.StatusName(status)} at radius {radius_km:.6f} km")
        selected_indexes = [site_index for model_index, (site_index, _covered) in enumerate(candidate_specs) if solver.Value(sites[model_index])]
        selected = tuple(self.parking_sites[site_index] for site_index in selected_indexes)
        # Coverage variables only need one-way implications in CP-SAT. Rebuild
        # actual coverage from the chosen sites for accurate reporting.
        covered_ids = set(healthcare_covered)
        for site_index in selected_indexes:
            covered_ids.update(coverage_sets[site_index])
        return (
            OptimizationResult(fleet_cap, radius_km, selected, len(covered_ids), target_clients, len(healthcare_covered), total_clients, solver.StatusName(status)),
            len(covered_ids & desert_client_ids),
        )

    def find_min_radius_epsilon_constraints(
        self,
        *,
        coverage_target: float,
        desert_client_ids: frozenset[str],
        desert_coverage_target: float,
        fleet_cap: int,
        time_limit_seconds: int | None = None,
    ) -> tuple[OptimizationResult, int]:
        """Find the smallest radius feasible under the ε constraints."""

        def solve(radius: float) -> tuple[OptimizationResult, int]:
            return self.solve_epsilon_constraints(radius, coverage_target=coverage_target, desert_client_ids=desert_client_ids, desert_coverage_target=desert_coverage_target, fleet_cap=fleet_cap, time_limit_seconds=time_limit_seconds)

        if self.uses_spatial_index:
            low, high, best = 0.0, self._spatial_search_upper_bound(), None
            while high - low > RADIUS_SEARCH_TOLERANCE_KM:
                middle = (low + high) / 2
                try:
                    candidate = solve(middle)
                except OptimizationError as exc:
                    if "solver returned INFEASIBLE" not in str(exc):
                        raise
                    low = middle
                else:
                    best, high = candidate, middle
            if best is None:
                best = solve(high)
            return best
        low, high, best = 0, len(self.dist_list) - 1, None
        while low <= high:
            middle = (low + high) // 2
            try:
                candidate = solve(self.dist_list[middle])
            except OptimizationError as exc:
                if "solver returned INFEASIBLE" not in str(exc):
                    raise
                low = middle + 1
            else:
                best, high = candidate, middle - 1
        if best is None:
            raise OptimizationError(f"No epsilon-constraint solution meets the targets with {fleet_cap} mobile vans")
        return best

    def _refine_for_local_coverage(self, result: OptimizationResult, coverage_target: float, time_limit_seconds: int | None) -> OptimizationResult:
        """Use spare fleet capacity to improve geographically local POI access.

        The primary search has already fixed the smallest radius that meets
        countywide client coverage.  This second model preserves that result's
        radius and coverage target, then maximizes the number of 5 km activity
        cells reached by a facility before maximizing activity demand reached.
        It is deliberately an objective, rather than another feasibility rule.
        """

        if result.budget <= len(result.selected_sites):
            return result
        try:
            from ortools.sat.python import cp_model
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise OptimizationError("OR-Tools is required; install requirements.txt") from exc

        client_sets, healthcare_covered = self.build_coverage_sets(result.radius_km)
        activity_demand: dict[str, int] = defaultdict(int)
        for activity_ids in self.client_activities.values():
            for activity_id in activity_ids:
                activity_demand[activity_id] += 1
        active_activity_ids = tuple(activity_demand)
        if not active_activity_ids:
            return result

        local_sets = [set() for _site in self.parking_sites]
        healthcare_local: set[str] = set()
        if self.uses_spatial_index:
            assert self.parking_index is not None and self.healthcare_index is not None
            for activity_id in active_activity_ids:
                location = self.poi_locations[activity_id]
                for site_index in self.parking_index.query_indices(location, result.radius_km):
                    local_sets[site_index].add(activity_id)
                if self.healthcare_index.query_indices(location, result.radius_km):
                    healthcare_local.add(activity_id)
        else:
            for activity_id in active_activity_ids:
                for site_index, distance in enumerate(self.parking_distances[activity_id]):
                    if distance <= result.radius_km + 1e-9:
                        local_sets[site_index].add(activity_id)
                if any(distance <= result.radius_km + 1e-9 for distance in self.healthcare_distances[activity_id]):
                    healthcare_local.add(activity_id)

        candidate_specs = [
            (site_index, client_sets[site_index] - healthcare_covered, local_sets[site_index])
            for site_index in range(len(self.parking_sites))
            if client_sets[site_index] - healthcare_covered or local_sets[site_index]
        ]
        if not candidate_specs:
            return result
        model = cp_model.CpModel()
        sites = [model.NewBoolVar(f"equity_site_{index}") for index in range(len(candidate_specs))]
        model.Add(sum(sites) <= result.budget)
        if self.min_van_separation_km > 0:
            for right, (right_site_index, _right_clients, _right_local) in enumerate(candidate_specs):
                right_site = self.parking_sites[right_site_index]
                for left, (left_site_index, _left_clients, _left_local) in enumerate(candidate_specs[:right]):
                    left_site = self.parking_sites[left_site_index]
                    if geodesic_distance_km(
                        left_site.longitude, left_site.latitude,
                        right_site.longitude, right_site.latitude,
                    ) < self.min_van_separation_km - 1e-9:
                        model.Add(sites[left] + sites[right] <= 1)

        by_client: dict[str, list[int]] = defaultdict(list)
        by_activity: dict[str, list[int]] = defaultdict(list)
        for model_index, (_site_index, covered_clients, covered_activities) in enumerate(candidate_specs):
            for client_id in covered_clients:
                by_client[client_id].append(model_index)
            for activity_id in covered_activities:
                by_activity[activity_id].append(model_index)
        covered_clients = {client_id: model.NewBoolVar(f"equity_client_{client_id}") for client_id in self.client_ids if client_id not in healthcare_covered}
        for client_id, variable in covered_clients.items():
            choices = by_client.get(client_id, [])
            if choices:
                model.Add(variable <= sum(sites[index] for index in choices))
            else:
                model.Add(variable == 0)
        model.Add(len(healthcare_covered) + sum(covered_clients.values()) >= math.ceil(len(self.client_ids) * coverage_target))

        cell_for_activity: dict[str, tuple[int, int]] = {}
        reference_latitude = sum(self.poi_locations[activity_id].latitude for activity_id in active_activity_ids) / len(active_activity_ids)
        latitude_step = LOCAL_EQUITY_CELL_KM / 111.32
        longitude_step = LOCAL_EQUITY_CELL_KM / max(111.32 * math.cos(math.radians(reference_latitude)), 1e-6)
        for activity_id in active_activity_ids:
            location = self.poi_locations[activity_id]
            cell_for_activity[activity_id] = (math.floor(location.latitude / latitude_step), math.floor(location.longitude / longitude_step))
        activities_by_cell: dict[tuple[int, int], list[str]] = defaultdict(list)
        for activity_id, cell in cell_for_activity.items():
            activities_by_cell[cell].append(activity_id)

        local_covered: dict[str, object] = {}
        for activity_id in active_activity_ids:
            if activity_id in healthcare_local:
                continue
            variable = model.NewBoolVar(f"equity_activity_{activity_id}")
            choices = by_activity.get(activity_id, [])
            if choices:
                model.Add(variable <= sum(sites[index] for index in choices))
            else:
                model.Add(variable == 0)
            local_covered[activity_id] = variable
        served_cells = []
        for cell, activity_ids in activities_by_cell.items():
            if any(activity_id in healthcare_local for activity_id in activity_ids):
                continue
            choices = [local_covered[activity_id] for activity_id in activity_ids if activity_id in local_covered]
            if not choices:
                continue
            variable = model.NewBoolVar(f"equity_cell_{cell[0]}_{cell[1]}")
            model.Add(variable <= sum(choices))
            served_cells.append(variable)
        total_activity_demand = sum(activity_demand.values())
        # One newly reached local cell outweighs all additional activity demand
        # in already reached cells, avoiding another high-level tradeoff knob.
        model.Maximize((total_activity_demand + 1) * sum(served_cells) + sum(activity_demand[activity_id] * variable for activity_id, variable in local_covered.items()))
        solver = cp_model.CpSolver()
        if time_limit_seconds:
            solver.parameters.max_time_in_seconds = time_limit_seconds
        solver.parameters.num_search_workers = 1
        status = solver.Solve(model)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return result
        selected_indexes = [site_index for model_index, (site_index, _clients, _activities) in enumerate(candidate_specs) if solver.Value(sites[model_index])]
        selected_sites = tuple(self.parking_sites[site_index] for site_index in selected_indexes)
        actually_covered = set(healthcare_covered)
        for site_index in selected_indexes:
            actually_covered.update(client_sets[site_index])
        refined = OptimizationResult(result.budget, result.radius_km, selected_sites, len(actually_covered), result.target_clients, len(healthcare_covered), result.total_clients, f"{solver.StatusName(status)}_LOCAL_EQUITY")
        if self.verbose and not self._search_in_progress:
            print(f"Budget {result.budget}: local-coverage refinement selected {len(selected_sites)} vans across {len(served_cells):,} candidate activity cells.")
        return refined

    def _print_budget_progress(self, budget: int, current: int, total: int, detail: str, *, complete: bool = False) -> None:
        """Render one in-place search bar for a single fleet budget."""

        if report_progress(f"Optimizing for k = {budget}", min(current, total), total):
            return
        if not self.verbose:
            return
        current = min(current, total)
        percent = round(100 * current / total) if total else 100
        width = 28
        filled = round(width * percent / 100)
        print(
            f"\rk={budget}: [{'#' * filled}{'-' * (width - filled)}] "
            f"{current}/{total} ({percent:3d}%) {detail}",
            end="\n" if complete else "",
            flush=True,
        )

    def find_min_radius(self, budget: int, coverage_target: float = 1.0, time_limit_seconds: int | None = None) -> OptimizationResult:
        """Binary-search the smallest distance threshold feasible within ``budget`` vans."""

        if budget < 0:
            raise ValueError("budget must be non-negative")
        if self.uses_spatial_index:
            return self._find_min_radius_spatial(budget, coverage_target, time_limit_seconds)
        low, high, best = 0, len(self.dist_list) - 1, None
        total_steps = max(1, math.ceil(math.log2(len(self.dist_list) + 1)))
        step = 0
        self._search_in_progress = True
        try:
            while low <= high:
                middle = (low + high) // 2
                step += 1
                self._print_budget_progress(budget, step, total_steps, f"radius {self.dist_list[middle]:.3f} km")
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
        finally:
            self._search_in_progress = False
        if best is None:
            raise OptimizationError(f"No solution meets the coverage target with {budget} mobile vans")
        result = OptimizationResult(budget, best.radius_km, best.selected_sites, best.covered_clients, best.target_clients, best.healthcare_covered_clients, best.total_clients, best.solver_status)
        self._search_in_progress = True
        try:
            result = self._refine_for_local_coverage(result, coverage_target, time_limit_seconds)
        finally:
            self._search_in_progress = False
        self._print_budget_progress(budget, total_steps, total_steps, f"{result.radius_km:.3f} km, {len(result.selected_sites)} vans", complete=True)
        return result

    def _spatial_search_upper_bound(self) -> float:
        locations = [*self.poi_locations.values(), *self.parking_sites, *self.healthcare_sites]
        if len(locations) < 2:
            return 0.0
        min_longitude, max_longitude = min(item.longitude for item in locations), max(item.longitude for item in locations)
        min_latitude, max_latitude = min(item.latitude for item in locations), max(item.latitude for item in locations)
        return geodesic_distance_km(min_longitude, min_latitude, max_longitude, max_latitude) + RADIUS_SEARCH_TOLERANCE_KM

    def _find_min_radius_spatial(self, budget: int, coverage_target: float, time_limit_seconds: int | None) -> OptimizationResult:
        """Find a radius to one-meter precision without a full distance matrix."""
        low, high, best = 0.0, self._spatial_search_upper_bound(), None
        total_steps = max(1, math.ceil(math.log2(max(high / RADIUS_SEARCH_TOLERANCE_KM, 1))))
        step = 0
        self._search_in_progress = True
        try:
            while high - low > RADIUS_SEARCH_TOLERANCE_KM:
                middle = (low + high) / 2
                step += 1
                self._print_budget_progress(budget, step, total_steps, f"radius {middle:.3f} km")
                try:
                    result = self.solve_set_cover(middle, coverage_target, time_limit_seconds)
                except OptimizationError as exc:
                    if "solver returned INFEASIBLE" not in str(exc):
                        raise
                    low = middle
                    continue
                if result.budget <= budget:
                    best, high = result, middle
                else:
                    low = middle
        finally:
            self._search_in_progress = False
        if best is None:
            best = self.solve_set_cover(high, coverage_target, time_limit_seconds)
        if best.budget > budget:
            raise OptimizationError(f"No spatial-index solution meets the coverage target with {budget} mobile vans")
        result = OptimizationResult(budget, best.radius_km, best.selected_sites, best.covered_clients, best.target_clients, best.healthcare_covered_clients, best.total_clients, best.solver_status)
        self._search_in_progress = True
        try:
            result = self._refine_for_local_coverage(result, coverage_target, time_limit_seconds)
        finally:
            self._search_in_progress = False
        self._print_budget_progress(budget, total_steps, total_steps, f"{result.radius_km:.3f} km, {len(result.selected_sites)} vans", complete=True)
        return result

    def pareto_frontier(self, k_min: int, k_max: int, coverage_target: float = 1.0, time_limit_seconds: int | None = None) -> list[OptimizationResult]:
        """Return ClientCover solutions for every inclusive mobile-van budget."""
        if k_min < 0 or k_max < k_min:
            raise ValueError("Require 0 <= k_min <= k_max")
        results: list[OptimizationResult] = []
        for budget in range(k_min, k_max + 1):
            results.append(self.find_min_radius(budget, coverage_target, time_limit_seconds))
        return results

    def epsilon_triangle_frontier(
        self,
        *,
        desert_client_ids: frozenset[str],
        k_min: int,
        k_max: int,
        coverage_min: float,
        coverage_max: float,
        desert_coverage_min: float,
        desert_coverage_max: float,
        time_limit_seconds: int | None = None,
    ) -> list[EpsilonTriangleResult]:
        """Solve the ten fixed ε-constraint policy profiles."""

        if k_min < 0 or k_max < k_min:
            raise ValueError("Require 0 <= k_min <= k_max")
        for name, value in (("coverage_min", coverage_min), ("coverage_max", coverage_max), ("desert_coverage_min", desert_coverage_min), ("desert_coverage_max", desert_coverage_max)):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if coverage_min > coverage_max or desert_coverage_min > desert_coverage_max:
            raise ValueError("epsilon minimum targets must not exceed maximum targets")

        results: list[EpsilonTriangleResult] = []
        seen_site_sets: dict[tuple[str, ...], str] = {}
        for profile in EPSILON_TRIANGLE_PROFILES:
            coverage_target = coverage_min + profile.coverage_weight * (coverage_max - coverage_min)
            desert_target = desert_coverage_min + profile.desert_weight * (desert_coverage_max - desert_coverage_min)
            fleet_cap = math.floor(k_max - profile.resource_weight * (k_max - k_min) + 0.5)
            try:
                result, desert_covered = self.find_min_radius_epsilon_constraints(
                    coverage_target=coverage_target,
                    desert_client_ids=desert_client_ids,
                    desert_coverage_target=desert_target,
                    fleet_cap=fleet_cap,
                    time_limit_seconds=time_limit_seconds,
                )
            except OptimizationError as exc:
                results.append(EpsilonTriangleResult(profile, coverage_target, desert_target, fleet_cap, None, desert_total_clients=len(desert_client_ids), infeasibility_reason=str(exc)))
                continue
            site_key = tuple(sorted(site.location_id for site in result.selected_sites))
            duplicate_of = seen_site_sets.setdefault(site_key, profile.profile_id)
            results.append(EpsilonTriangleResult(profile, coverage_target, desert_target, fleet_cap, result, desert_covered, len(desert_client_ids), duplicate_of="" if duplicate_of == profile.profile_id else duplicate_of))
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


def write_epsilon_triangle_csv(results: Iterable[EpsilonTriangleResult], output_csv: str | Path) -> Path:
    """Write all fixed triangle profiles, including infeasible and duplicate plans."""

    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "solution_id", "profile_id", "coverage_weight", "desert_weight", "resource_weight",
        "coverage_target", "desert_coverage_target", "fleet_cap", "radius_km", "mobile_van_count",
        "covered_clients", "target_clients", "total_clients", "healthcare_covered_clients",
        "desert_covered_clients", "desert_target_clients", "desert_total_clients", "solver_status",
        "infeasibility_reason", "duplicate_of", "site_id", "site_name", "longitude", "latitude",
        "amenity", "parking", "address", "row_type",
    )
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for triangle in results:
            result, profile = triangle.result, triangle.profile
            desert_target_clients = math.ceil(triangle.desert_total_clients * triangle.desert_coverage_target)
            common = {
                "solution_id": triangle.solution_id, "profile_id": profile.profile_id,
                "coverage_weight": f"{profile.coverage_weight:.6g}", "desert_weight": f"{profile.desert_weight:.6g}", "resource_weight": f"{profile.resource_weight:.6g}",
                "coverage_target": f"{triangle.coverage_target:.6g}", "desert_coverage_target": f"{triangle.desert_coverage_target:.6g}", "fleet_cap": triangle.fleet_cap,
                "radius_km": f"{result.radius_km:.9f}" if result else "", "mobile_van_count": len(result.selected_sites) if result else 0,
                "covered_clients": result.covered_clients if result else 0, "target_clients": result.target_clients if result else 0,
                "total_clients": result.total_clients if result else 0, "healthcare_covered_clients": result.healthcare_covered_clients if result else 0,
                "desert_covered_clients": triangle.desert_covered_clients, "desert_target_clients": desert_target_clients,
                "desert_total_clients": triangle.desert_total_clients, "solver_status": result.solver_status if result else "INFEASIBLE",
                "infeasibility_reason": triangle.infeasibility_reason, "duplicate_of": triangle.duplicate_of,
            }
            sites = result.selected_sites if result and result.selected_sites else (None,)
            for site in sites:
                metadata = site.metadata if site else {}
                writer.writerow({**common, "site_id": site.location_id if site else "", "site_name": site.name if site else "", "longitude": site.longitude if site else "", "latitude": site.latitude if site else "", "amenity": metadata.get("amenity", "") if metadata else "", "parking": metadata.get("parking", "") if metadata else "", "address": metadata.get("address", "") if metadata else "", "row_type": "mobile_van" if site else "summary"})
    return destination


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


def coverage_concentration(result: OptimizationResult, optimizer: MobileVaccinationOptimizer) -> dict[str, int]:
    """Measure how few serviced activity POIs explain client coverage.

    The final field is a greedy set-cover diagnostic: the number of activity
    POIs needed to account for 95% of the clients covered by this solution.
    """

    service_sites = [*result.selected_sites, *optimizer.healthcare_sites]
    if not service_sites:
        return {"covered_clients": 0, "serviced_activity_pois": 0, "activity_pois_for_95pct_covered_clients": 0}
    service_index = SpatialFacilityIndex(service_sites)
    activity_clients: dict[str, set[str]] = defaultdict(set)
    for client_id, activities in optimizer.client_activities.items():
        for activity_id in activities:
            if service_index.query_indices(optimizer.poi_locations[activity_id], result.radius_km):
                activity_clients[activity_id].add(client_id)
    covered_clients = set().union(*activity_clients.values()) if activity_clients else set()
    required = math.ceil(len(covered_clients) * 0.95)
    remaining = set(covered_clients)
    selected_pois = 0
    while remaining:
        _activity_id, clients = max(activity_clients.items(), key=lambda item: len(item[1] & remaining))
        newly_covered = clients & remaining
        if not newly_covered:
            break
        remaining.difference_update(newly_covered)
        selected_pois += 1
        if len(covered_clients) - len(remaining) >= required:
            break
    return {
        "covered_clients": len(covered_clients),
        "serviced_activity_pois": len(activity_clients),
        "activity_pois_for_95pct_covered_clients": selected_pois,
    }


def write_coverage_concentration_csv(scenarios: Iterable[tuple[str, MobileVaccinationOptimizer, Iterable[OptimizationResult]]], output_csv: str | Path) -> Path:
    """Write coverage-concentration diagnostics for all sensitivity solutions."""

    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ("scenario", "solution_id", "budget", "radius_km", "mobile_van_count", "covered_clients", "serviced_activity_pois", "activity_pois_for_95pct_covered_clients")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for scenario, optimizer, results in scenarios:
            for result in results:
                writer.writerow({"scenario": scenario, "solution_id": result.solution_id, "budget": result.budget, "radius_km": f"{result.radius_km:.9f}", "mobile_van_count": len(result.selected_sites), **coverage_concentration(result, optimizer)})
    return destination


def prepare_mobile_van_optimizer(*, county: str, state: str, trip_legs_csv: str | Path, poi_csv: str | Path, data_dir: str | Path = "data", max_distance_pairs: int = DEFAULT_MAX_DISTANCE_PAIRS, cluster_radius_km: float = DEFAULT_CLUSTER_RADIUS_KM, enable_clustering: bool = True, min_van_separation_km: float = DEFAULT_MIN_VAN_SEPARATION_KM) -> tuple[MobileVaccinationOptimizer, Path, Path]:
    """Load one reusable routine-placement model and its facility inventories."""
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
    optimizer = MobileVaccinationOptimizer.from_csv(trip_legs_csv, poi_csv, parking_csv, healthcare_csv, verbose=True, max_distance_pairs=max_distance_pairs, cluster_radius_km=cluster_radius_km, enable_clustering=enable_clustering, min_van_separation_km=min_van_separation_km)
    return optimizer, Path(parking_csv), Path(healthcare_csv)


def run_optimizer(*, county: str, state: str, trip_legs_csv: str | Path, poi_csv: str | Path, output_csv: str | Path, data_dir: str | Path = "data", k_min: int = 1, k_max: int = 10, coverage_target: float = 1.0, time_limit_seconds: int | None = None, max_distance_pairs: int = DEFAULT_MAX_DISTANCE_PAIRS, cluster_radius_km: float = DEFAULT_CLUSTER_RADIUS_KM, enable_clustering: bool = True, min_van_separation_km: float = DEFAULT_MIN_VAN_SEPARATION_KM, prepared_optimizer: MobileVaccinationOptimizer | None = None, parking_csv: str | Path | None = None, healthcare_csv: str | Path | None = None) -> tuple[Path, Path, Path]:
    """Download/reuse facility inventories, solve the frontier, and write it.

    ``prepared_optimizer`` is an internal reuse hook for multi-profile runs;
    omitting it retains the established standalone and CLI behavior.
    """

    if prepared_optimizer is None:
        optimizer, prepared_parking_csv, prepared_healthcare_csv = prepare_mobile_van_optimizer(
            county=county, state=state, trip_legs_csv=trip_legs_csv, poi_csv=poi_csv,
            data_dir=data_dir, max_distance_pairs=max_distance_pairs,
            cluster_radius_km=cluster_radius_km, enable_clustering=enable_clustering,
            min_van_separation_km=min_van_separation_km,
        )
    else:
        if parking_csv is None or healthcare_csv is None:
            raise ValueError("parking_csv and healthcare_csv are required with prepared_optimizer")
        optimizer = prepared_optimizer
        prepared_parking_csv, prepared_healthcare_csv = Path(parking_csv), Path(healthcare_csv)
    print("Searching the mobile-van Pareto frontier...")
    results = optimizer.pareto_frontier(k_min, k_max, coverage_target, time_limit_seconds)
    print("Writing frontier CSV...")
    write_frontier_csv(results, output_csv)
    print(f"Frontier CSV written: {output_csv}")
    return Path(output_csv), prepared_parking_csv, prepared_healthcare_csv


def run_epsilon_triangle_frontier(*, county: str, state: str, trip_legs_csv: str | Path, poi_csv: str | Path, population_csv: str | Path, output_csv: str | Path, data_dir: str | Path = "data", k_min: int = 1, k_max: int = 6, coverage_min: float = 0.70, coverage_max: float = 0.95, desert_coverage_min: float = 0.50, desert_coverage_max: float = 0.95, time_limit_seconds: int | None = None, max_distance_pairs: int = DEFAULT_MAX_DISTANCE_PAIRS, cluster_radius_km: float = DEFAULT_CLUSTER_RADIUS_KM, enable_clustering: bool = True, min_van_separation_km: float = DEFAULT_MIN_VAN_SEPARATION_KM) -> tuple[Path, Path, Path, Path]:
    """Run the fixed ten-profile MUA/P ε-constraint placement frontier."""

    from vaxim.preprocessing.data_downloader import DatasetDownloader

    downloader = DatasetDownloader(data_dir)
    print("Downloading or reusing OSM parking, healthcare, and HRSA MUA/P inputs...")
    parking_csv = downloader.download_osm_parking_locations(county=county, state=state)
    healthcare_csv = downloader.download_osm_healthcare_locations(county=county, state=state)
    mua_geojson = downloader.download_hrsa_mua_polygons(county=county, state=state)
    optimizer = MobileVaccinationOptimizer.from_csv(
        trip_legs_csv, poi_csv, parking_csv, healthcare_csv, verbose=True,
        max_distance_pairs=max_distance_pairs, cluster_radius_km=cluster_radius_km,
        enable_clustering=enable_clustering, min_van_separation_km=min_van_separation_km,
    )
    desert_client_ids = frozenset(load_mua_resident_homes(population_csv, mua_geojson, optimizer.client_ids, progress_label="Classifying MUA/P-resident clients"))
    print(f"MUA/P-resident optimizer clients: {len(desert_client_ids):,}")
    results = optimizer.epsilon_triangle_frontier(
        desert_client_ids=desert_client_ids, k_min=k_min, k_max=k_max,
        coverage_min=coverage_min, coverage_max=coverage_max,
        desert_coverage_min=desert_coverage_min, desert_coverage_max=desert_coverage_max,
        time_limit_seconds=time_limit_seconds,
    )
    write_epsilon_triangle_csv(results, output_csv)
    return Path(output_csv), parking_csv, healthcare_csv, mua_geojson


def run_sensitivity_analysis(*, county: str, state: str, trip_legs_csv: str | Path, poi_csv: str | Path, output_csv: str | Path, data_dir: str | Path = "data", k_min: int = 1, k_max: int = 10, coverage_target: float = 0.95, time_limit_seconds: int | None = None, max_distance_pairs: int = DEFAULT_MAX_DISTANCE_PAIRS, cluster_radius_km: float = DEFAULT_CLUSTER_RADIUS_KM, enable_clustering: bool = True) -> dict[str, Path]:
    """Run routine-path, full-coverage, and no-healthcare sensitivity frontiers."""

    from vaxim.preprocessing.data_downloader import DatasetDownloader

    destination = Path(output_csv)
    downloader = DatasetDownloader(data_dir)
    print("Downloading or reusing OSM parking and healthcare inputs once for all sensitivity scenarios...")
    parking_csv = downloader.download_osm_parking_locations(county=county, state=state)
    healthcare_csv = downloader.download_osm_healthcare_locations(county=county, state=state)
    common = dict(verbose=True, max_distance_pairs=max_distance_pairs, cluster_radius_km=cluster_radius_km, enable_clustering=enable_clustering)
    with_healthcare = MobileVaccinationOptimizer.from_csv(trip_legs_csv, poi_csv, parking_csv, healthcare_csv, **common)
    without_healthcare = MobileVaccinationOptimizer.from_csv(trip_legs_csv, poi_csv, parking_csv, healthcare_csv, use_existing_healthcare=False, **common)
    scenarios = (("routine_path", with_healthcare, coverage_target), ("full_coverage", with_healthcare, 1.0), ("without_existing_healthcare", without_healthcare, coverage_target))
    completed: list[tuple[str, MobileVaccinationOptimizer, list[OptimizationResult]]] = []
    paths: dict[str, Path] = {"parking": parking_csv, "healthcare": healthcare_csv}
    for name, optimizer, target in scenarios:
        print(f"\n=== Sensitivity scenario: {name} (coverage target {target:.0%}) ===")
        results = optimizer.pareto_frontier(k_min, k_max, target, time_limit_seconds)
        scenario_output = destination if name == "routine_path" else destination.with_name(f"{destination.stem}_{name}{destination.suffix}")
        paths[name] = write_frontier_csv(results, scenario_output)
        completed.append((name, optimizer, results))
    paths["coverage_concentration"] = write_coverage_concentration_csv(completed, destination.with_name("coverage_concentration.csv"))
    print(f"Coverage-concentration diagnostics: {paths['coverage_concentration']}")
    return paths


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
    parser.add_argument("--epsilon-triangle-frontier", action="store_true", help="write the fixed 10-profile coverage/MUA-P/resources frontier")
    parser.add_argument("--population", help="synthetic population CSV; required for --epsilon-triangle-frontier")
    parser.add_argument("--coverage-min", type=float, default=0.70, help="overall coverage floor at the coverage-light triangle edge")
    parser.add_argument("--coverage-max", type=float, default=0.95, help="overall coverage floor at the coverage-heavy triangle edge")
    parser.add_argument("--desert-coverage-min", type=float, default=0.50, help="MUA/P coverage floor at the desert-light triangle edge")
    parser.add_argument("--desert-coverage-max", type=float, default=0.95, help="MUA/P coverage floor at the desert-heavy triangle edge")
    parser.add_argument("--max-distance-pairs", type=int, default=DEFAULT_MAX_DISTANCE_PAIRS, help="cluster activity locations only above this pair-count threshold")
    parser.add_argument("--cluster-radius-km", type=float, default=DEFAULT_CLUSTER_RADIUS_KM, help="greedy activity-location clustering radius when the threshold is exceeded")
    parser.add_argument("--min-van-separation-km", type=float, default=DEFAULT_MIN_VAN_SEPARATION_KM, help="minimum distance between selected routine vans; set 0 to disable")
    parser.add_argument("--disable-clustering", action="store_true", help="use spatial indexing on original activity locations instead of clustering")
    parser.add_argument("--sensitivity-analysis", action="store_true", help="also run full-coverage and no-existing-healthcare sensitivity frontiers")
    args = parser.parse_args()
    if args.epsilon_triangle_frontier:
        if not args.population:
            parser.error("--population is required with --epsilon-triangle-frontier")
        output, parking, healthcare, mua = run_epsilon_triangle_frontier(county=args.county, state=args.state, trip_legs_csv=args.trip_legs, poi_csv=args.pois, population_csv=args.population, output_csv=args.output, data_dir=args.data_dir, k_min=args.k_min, k_max=args.k_max, coverage_min=args.coverage_min, coverage_max=args.coverage_max, desert_coverage_min=args.desert_coverage_min, desert_coverage_max=args.desert_coverage_max, time_limit_seconds=args.time_limit_seconds, max_distance_pairs=args.max_distance_pairs, cluster_radius_km=args.cluster_radius_km, enable_clustering=not args.disable_clustering, min_van_separation_km=args.min_van_separation_km)
        print(f"Parking candidates: {parking}")
        print(f"Existing healthcare locations: {healthcare}")
        print(f"MUA/P polygons: {mua}")
        print(f"Epsilon triangle frontier: {output}")
    elif args.sensitivity_analysis:
        paths = run_sensitivity_analysis(county=args.county, state=args.state, trip_legs_csv=args.trip_legs, poi_csv=args.pois, output_csv=args.output, data_dir=args.data_dir, k_min=args.k_min, k_max=args.k_max, coverage_target=args.coverage_target, time_limit_seconds=args.time_limit_seconds, max_distance_pairs=args.max_distance_pairs, cluster_radius_km=args.cluster_radius_km, enable_clustering=not args.disable_clustering)
        for name, path in paths.items():
            print(f"{name}: {path}")
    else:
        output, parking, healthcare = run_optimizer(county=args.county, state=args.state, trip_legs_csv=args.trip_legs, poi_csv=args.pois, output_csv=args.output, data_dir=args.data_dir, k_min=args.k_min, k_max=args.k_max, coverage_target=args.coverage_target, time_limit_seconds=args.time_limit_seconds, max_distance_pairs=args.max_distance_pairs, cluster_radius_km=args.cluster_radius_km, enable_clustering=not args.disable_clustering, min_van_separation_km=args.min_van_separation_km)
        print(f"Parking candidates: {parking}")
        print(f"Existing healthcare locations: {healthcare}")
        print(f"Pareto frontier: {output}")


if __name__ == "__main__":
    main()
