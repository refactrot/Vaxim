"""Spatial inputs, distance indexing, and result types for placement solvers."""
from __future__ import annotations
import csv
import heapq
import json
import math
from array import array
from collections import defaultdict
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

LOCAL_EQUITY_CELL_KM = 5.0

class OptimizationError(RuntimeError):
    """Raised when optimizer inputs are invalid or the MILP cannot be solved."""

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
