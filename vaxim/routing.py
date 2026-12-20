"""Multi-depot mobile-vaccination routing with capacity-aware reload trips.

The module deliberately separates operational route planning from Vaxim's
county-scale site-placement optimizer.  A vaccination site is served once in a
planning horizon.  Whenever a van needs another load, it completes its current
depot-to-depot trip and starts a new one from a selected depot.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, timedelta
import heapq
import math
from pathlib import Path
from typing import Mapping, Sequence


EARTH_RADIUS_KM = 6371.0088


class RoutingError(ValueError):
    """Raised when routing inputs are internally inconsistent."""


class RoutingDependencyError(RuntimeError):
    """Reserved for routing backends that require an unavailable dependency."""


class NoPathError(RoutingError):
    """Raised when snapped road nodes cannot be connected by directed edges."""


@dataclass(frozen=True)
class Depot:
    """A depot at which a van may start, end, and reload a trip."""

    depot_id: str
    latitude: float
    longitude: float


@dataclass(frozen=True)
class VaccinationStop:
    """A required vaccination service location."""

    stop_id: str
    latitude: float
    longitude: float
    doses_required: int
    service_minutes: int
    display_name: str = ""


@dataclass(frozen=True)
class RoutingOptions:
    """Operational assumptions for :func:`plan_routes`."""

    van_dose_capacity: int
    daily_route_minutes: int = 480
    estimated_speed_kph: float = 40.0
    solver_time_limit_seconds: float = 2.0


@dataclass(frozen=True)
class RouteStop:
    """A scheduled stop in visit order."""

    stop_id: str
    latitude: float
    longitude: float
    doses_delivered: int
    service_minutes: int
    display_name: str = ""


@dataclass(frozen=True)
class VanTrip:
    """One capacity-limited depot-to-depot van trip."""

    date: date
    van_id: str
    trip_number: int
    depot_id: str
    stops: tuple[RouteStop, ...]
    doses_loaded: int
    doses_delivered: int
    travel_minutes: int
    service_minutes: int

    @property
    def total_minutes(self) -> int:
        return self.travel_minutes + self.service_minutes


@dataclass(frozen=True)
class UnscheduledStop:
    """A required stop that did not fit within the requested horizon."""

    stop_id: str
    reason: str


@dataclass(frozen=True)
class RoutingPlan:
    """Auditable result of a call to :func:`plan_routes`."""

    start_date: date
    horizon_days: int
    trips: tuple[VanTrip, ...]
    unscheduled_stops: tuple[UnscheduledStop, ...]
    travel_time_source: str
    solver_status: str
    ordering_method: str = "OR_TOOLS"

    @property
    def scheduled_stop_ids(self) -> tuple[str, ...]:
        return tuple(stop.stop_id for trip in self.trips for stop in trip.stops)

    @property
    def total_travel_minutes(self) -> int:
        return sum(trip.travel_minutes for trip in self.trips)


@dataclass(frozen=True)
class RoadGraph:
    """A directed, length-weighted road graph loaded from Vaxim edge CSVs."""

    nodes: Mapping[str, tuple[float, float]]
    adjacency: Mapping[str, tuple[tuple[str, float], ...]]

    def nearest_node(self, latitude_longitude: tuple[float, float]) -> str:
        """Return the graph node nearest to a ``(latitude, longitude)`` point."""

        latitude, longitude = _validate_latlon(latitude_longitude, "coordinate")
        if not self.nodes:
            raise RoutingError("road graph contains no nodes")
        return min(
            self.nodes,
            key=lambda node_id: (_haversine_km(latitude, longitude, *self.nodes[node_id]), node_id),
        )

    def shortest_path(self, start_latlon: tuple[float, float], end_latlon: tuple[float, float]) -> tuple[list[str], float]:
        """Return an A* node path and its edge-length cost in meters."""

        start, target = self.nearest_node(start_latlon), self.nearest_node(end_latlon)
        if start == target:
            return [start], 0.0
        queue: list[tuple[float, float, str]] = [(0.0, 0.0, start)]
        best_cost = {start: 0.0}
        predecessor: dict[str, str] = {}
        while queue:
            _priority, cost, node = heapq.heappop(queue)
            if cost != best_cost.get(node):
                continue
            if node == target:
                return _reconstruct_path(predecessor, target), cost
            for neighbour, edge_cost in self.adjacency.get(node, ()):
                next_cost = cost + edge_cost
                if next_cost >= best_cost.get(neighbour, math.inf):
                    continue
                best_cost[neighbour] = next_cost
                predecessor[neighbour] = node
                latitude, longitude = self.nodes[neighbour]
                target_latitude, target_longitude = self.nodes[target]
                heuristic = _haversine_km(latitude, longitude, target_latitude, target_longitude) * 1000
                heapq.heappush(queue, (next_cost + heuristic, next_cost, neighbour))
        raise NoPathError(f"no directed path exists from snapped node {start!r} to {target!r}")


def load_road_graph(edge_csv: str | Path) -> RoadGraph:
    """Load the directed edge CSV written by ``download_osm_road_edges``."""

    source = Path(edge_csv)
    if not source.is_file():
        raise FileNotFoundError(f"road edge CSV was not found: {source}")
    required = {
        "from_node_id", "to_node_id", "from_latitude", "from_longitude",
        "to_latitude", "to_longitude", "length_meters",
    }
    nodes: dict[str, tuple[float, float]] = {}
    edge_weights: dict[tuple[str, str], float] = {}
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        missing = required - fields
        if missing:
            raise RoutingError(f"road edge CSV is missing columns: {', '.join(sorted(missing))}")
        for line_number, row in enumerate(reader, 2):
            origin, destination = (row.get("from_node_id") or "").strip(), (row.get("to_node_id") or "").strip()
            if not origin or not destination:
                raise RoutingError(f"road edge CSV line {line_number} has an empty node ID")
            try:
                first = (float(row["from_latitude"]), float(row["from_longitude"]))
                second = (float(row["to_latitude"]), float(row["to_longitude"]))
                length = float(row["length_meters"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RoutingError(f"road edge CSV line {line_number} has invalid coordinates or length") from exc
            _validate_latlon(first, f"road edge CSV line {line_number}")
            _validate_latlon(second, f"road edge CSV line {line_number}")
            if not math.isfinite(length) or length < 0:
                raise RoutingError(f"road edge CSV line {line_number} has an invalid length_meters value")
            for node_id, coordinates in ((origin, first), (destination, second)):
                existing = nodes.setdefault(node_id, coordinates)
                if existing != coordinates:
                    raise RoutingError(f"road edge CSV has conflicting coordinates for node {node_id!r}")
            key = (origin, destination)
            edge_weights[key] = min(length, edge_weights.get(key, math.inf))
    adjacency: dict[str, list[tuple[str, float]]] = {node_id: [] for node_id in nodes}
    for (origin, destination), length in edge_weights.items():
        adjacency[origin].append((destination, length))
    return RoadGraph(nodes, {node_id: tuple(sorted(edges)) for node_id, edges in adjacency.items()})


def shortest_path(
    edge_csv: str | Path,
    start_latlon: tuple[float, float],
    end_latlon: tuple[float, float],
) -> list[str]:
    """Return A*'s shortest directed node-ID path between two lat/lon points.

    The endpoints are snapped to the closest nodes in the edge CSV. Edge
    ``length_meters`` values are the path cost and straight-line Haversine
    distance supplies A*'s heuristic.
    """

    graph = load_road_graph(edge_csv)
    return graph.shortest_path(start_latlon, end_latlon)[0]


@dataclass(frozen=True)
class _TripCandidate:
    depot: Depot
    stops: tuple[VaccinationStop, ...]
    ordered_stops: tuple[VaccinationStop, ...]
    travel_minutes: int

    @property
    def service_minutes(self) -> int:
        return sum(stop.service_minutes for stop in self.stops)

    @property
    def total_minutes(self) -> int:
        return self.travel_minutes + self.service_minutes

    @property
    def doses(self) -> int:
        return sum(stop.doses_required for stop in self.stops)


def plan_routes(
    start_date: date | str,
    horizon_days: int,
    van_count: int,
    depots: Sequence[Depot],
    vaccination_stops: Sequence[VaccinationStop],
    options: RoutingOptions,
    *,
    travel_minutes: Mapping[object, float] | None = None,
) -> RoutingPlan:
    """Schedule every feasible stop once across depot-returning van trips.

    ``travel_minutes`` accepts either ``("from", "to")`` keys or the
    string key ``"from|to"``.  When a directed edge is absent, the planner
    estimates it from Haversine distance and ``options.estimated_speed_kph``.
    The returned schedule is the best feasible OR-Tools heuristic solution,
    not a proof of a globally optimal solution.
    """

    start = _coerce_date(start_date)
    _validate_inputs(horizon_days, van_count, depots, vaccination_stops, options)
    if not vaccination_stops:
        return RoutingPlan(start, horizon_days, (), (), "provided matrix" if travel_minutes else "haversine estimate", "EMPTY")

    matrix = _TravelTimes(depots, vaccination_stops, travel_minutes, options.estimated_speed_kph)
    pending = sorted(vaccination_stops, key=lambda stop: (-stop.doses_required, -stop.service_minutes, stop.stop_id))
    impossible: list[UnscheduledStop] = []
    feasible: list[VaccinationStop] = []
    for stop in pending:
        if stop.doses_required > options.van_dose_capacity:
            impossible.append(UnscheduledStop(stop.stop_id, "demand exceeds van dose capacity"))
        else:
            feasible.append(stop)

    candidates: list[_TripCandidate] = []
    while feasible:
        trip = _build_trip(feasible, depots, matrix, options)
        if trip is None:
            stop = feasible.pop(0)
            impossible.append(UnscheduledStop(stop.stop_id, "stop cannot fit within one depot-returning workday trip"))
            continue
        selected = {stop.stop_id for stop in trip.stops}
        feasible = [stop for stop in feasible if stop.stop_id not in selected]
        candidates.append(trip)

    trips, overflow = _assign_trips(candidates, start, horizon_days, van_count, options.daily_route_minutes)
    unscheduled = [*impossible, *(UnscheduledStop(stop_id, "planning horizon has insufficient van time") for stop_id in overflow)]
    source = "provided matrix with Haversine fallback" if matrix.used_fallback and travel_minutes else ("provided matrix" if travel_minutes else "Haversine estimate")
    status = "PARTIAL" if unscheduled else ("FEASIBLE_PYTHON" if matrix.used_python_fallback else "FEASIBLE_OR_TOOLS")
    method = "PYTHON" if matrix.used_python_fallback else "OR_TOOLS"
    return RoutingPlan(start, horizon_days, tuple(trips), tuple(sorted(unscheduled, key=lambda item: item.stop_id)), source, status, method)


def _build_trip(
    available: Sequence[VaccinationStop],
    depots: Sequence[Depot],
    matrix: "_TravelTimes",
    options: RoutingOptions,
) -> _TripCandidate | None:
    """Build a compact trip with cheap insertions, then optimize it once."""

    chosen: list[VaccinationStop] = []
    while True:
        used_doses = sum(stop.doses_required for stop in chosen)
        additions: list[tuple[int, VaccinationStop]] = []
        for stop in available:
            if stop in chosen or used_doses + stop.doses_required > options.van_dose_capacity:
                continue
            estimate = _append_trip_estimate([*chosen, stop], depots, matrix)
            service = sum(item.service_minutes for item in chosen) + stop.service_minutes
            if estimate + service <= options.daily_route_minutes:
                additions.append((estimate, stop))
        if not additions:
            break
        _estimate, selected = min(additions, key=lambda item: (item[0], -item[1].doses_required, item[1].stop_id))
        chosen.append(selected)
    if not chosen:
        return None
    return _best_depot_route(chosen, depots, matrix, options)


def _append_trip_estimate(
    stops: Sequence[VaccinationStop], depots: Sequence[Depot], matrix: "_TravelTimes",
) -> int:
    """Upper-bound a depot tour by appending stops in their current order."""

    best = math.inf
    for depot in depots:
        nodes = [depot.depot_id, *(stop.stop_id for stop in stops), depot.depot_id]
        best = min(best, sum(matrix.minutes(origin, destination) for origin, destination in zip(nodes, nodes[1:])))
    return int(best)


def _best_depot_route(
    stops: Sequence[VaccinationStop], depots: Sequence[Depot], matrix: "_TravelTimes", options: RoutingOptions,
) -> _TripCandidate | None:
    candidates: list[_TripCandidate] = []
    for depot in depots:
        ordered, travel = _order_stops(depot, stops, matrix, options)
        candidates.append(_TripCandidate(depot, tuple(stops), ordered, travel))
    return min(candidates, key=lambda item: (item.travel_minutes, item.depot.depot_id, tuple(stop.stop_id for stop in item.ordered_stops))) if candidates else None


def _order_stops(depot: Depot, stops: Sequence[VaccinationStop], matrix: "_TravelTimes", options: RoutingOptions) -> tuple[tuple[VaccinationStop, ...], int]:
    """Use OR-Tools when allowed, otherwise order the trip in pure Python."""

    if matrix.used_python_fallback:
        return _order_stops_python(depot, stops, matrix)
    try:
        return _order_stops_ortools(depot, stops, matrix, options)
    except ImportError:
        matrix.used_python_fallback = True
        return _order_stops_python(depot, stops, matrix)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 4551:
            raise
        matrix.used_python_fallback = True
        return _order_stops_python(depot, stops, matrix)


def _order_stops_ortools(depot: Depot, stops: Sequence[VaccinationStop], matrix: "_TravelTimes", options: RoutingOptions) -> tuple[tuple[VaccinationStop, ...], int]:
    """Use OR-Tools' routing search for a single depot-returning trip."""

    from ortools.constraint_solver import pywrapcp, routing_enums_pb2

    nodes: list[Depot | VaccinationStop] = [depot, *stops]
    manager = pywrapcp.RoutingIndexManager(len(nodes), 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def callback(from_index: int, to_index: int) -> int:
        return matrix.minutes(nodes[manager.IndexToNode(from_index)].depot_id if isinstance(nodes[manager.IndexToNode(from_index)], Depot) else nodes[manager.IndexToNode(from_index)].stop_id, nodes[manager.IndexToNode(to_index)].depot_id if isinstance(nodes[manager.IndexToNode(to_index)], Depot) else nodes[manager.IndexToNode(to_index)].stop_id)

    transit = routing.RegisterTransitCallback(callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit)
    search = pywrapcp.DefaultRoutingSearchParameters()
    search.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    solution = routing.SolveWithParameters(search)
    if solution is None:
        raise RoutingError("OR-Tools could not order a nonempty depot trip")
    index = routing.Start(0)
    order: list[VaccinationStop] = []
    travel = 0
    while not routing.IsEnd(index):
        next_index = solution.Value(routing.NextVar(index))
        travel += callback(index, next_index)
        node = nodes[manager.IndexToNode(next_index)]
        if isinstance(node, VaccinationStop):
            order.append(node)
        index = next_index
    return tuple(order), travel


def _order_stops_python(depot: Depot, stops: Sequence[VaccinationStop], matrix: "_TravelTimes") -> tuple[tuple[VaccinationStop, ...], int]:
    """Order a depot trip without native dependencies; solve small trips exactly."""

    ordered = tuple(sorted(stops, key=lambda stop: stop.stop_id))
    ids = [stop.stop_id for stop in ordered]
    depot_id = depot.depot_id
    if len(ordered) <= 10:
        # Held-Karp: each state stores the cheapest directed path from the
        # depot through a subset, ending at one stop. Ties use stop IDs.
        states: dict[tuple[int, int], tuple[int, tuple[int, ...]]] = {}
        for index, stop_id in enumerate(ids):
            states[(1 << index, index)] = (matrix.minutes(depot_id, stop_id), (index,))
        for mask in range(1, 1 << len(ordered)):
            for last in range(len(ordered)):
                current = states.get((mask, last))
                if current is None:
                    continue
                cost, path = current
                for next_index in range(len(ordered)):
                    bit = 1 << next_index
                    if mask & bit:
                        continue
                    key = (mask | bit, next_index)
                    candidate = (cost + matrix.minutes(ids[last], ids[next_index]), (*path, next_index))
                    if key not in states or candidate < states[key]:
                        states[key] = candidate
        full_mask = (1 << len(ordered)) - 1
        travel, path = min(
            (cost + matrix.minutes(ids[last], depot_id), path)
            for last in range(len(ordered))
            for cost, path in (states[(full_mask, last)],)
        )
        return tuple(ordered[index] for index in path), travel

    # Bound work for unusually large trips. The normal 120-minute service
    # time permits at most four stops in an eight-hour workday.
    remaining = {stop.stop_id: stop for stop in ordered}
    route: list[VaccinationStop] = []
    current_id = depot_id
    travel = 0
    while remaining:
        next_id = min(remaining, key=lambda stop_id: (matrix.minutes(current_id, stop_id), stop_id))
        travel += matrix.minutes(current_id, next_id)
        route.append(remaining.pop(next_id))
        current_id = next_id
    return tuple(route), travel + matrix.minutes(current_id, depot_id)


def _assign_trips(candidates: Sequence[_TripCandidate], start: date, horizon_days: int, van_count: int, daily_limit: int) -> tuple[list[VanTrip], list[str]]:
    """Pack trips into slots without sending two vans to one site on one day."""

    slots = [
        {"date": start + timedelta(days=day), "van_id": f"van-{van + 1}", "minutes": 0, "trip_count": 0}
        for day in range(horizon_days) for van in range(van_count)
    ]
    locations_by_date: dict[date, set[tuple[float, float]]] = {}
    result: list[VanTrip] = []
    overflow: list[str] = []
    for candidate in sorted(candidates, key=lambda item: (-item.total_minutes, -item.doses, tuple(stop.stop_id for stop in item.ordered_stops))):
        candidate_locations = {_location_key(stop) for stop in candidate.stops}
        feasible_slots = [
            slot for slot in slots
            if slot["minutes"] + candidate.total_minutes <= daily_limit
            and not candidate_locations.intersection(locations_by_date.get(slot["date"], set()))
        ]
        if not feasible_slots:
            overflow.extend(stop.stop_id for stop in candidate.stops)
            continue
        slot = min(feasible_slots, key=lambda item: (item["minutes"], item["date"], item["van_id"]))
        slot["minutes"] += candidate.total_minutes
        slot["trip_count"] += 1
        locations_by_date.setdefault(slot["date"], set()).update(candidate_locations)
        result.append(VanTrip(slot["date"], slot["van_id"], slot["trip_count"], candidate.depot.depot_id, tuple(RouteStop(stop.stop_id, stop.latitude, stop.longitude, stop.doses_required, stop.service_minutes, stop.display_name) for stop in candidate.ordered_stops), candidate.doses, candidate.doses, candidate.travel_minutes, candidate.service_minutes))
    return sorted(result, key=lambda item: (item.date, item.van_id, item.trip_number)), overflow


def _location_key(stop: VaccinationStop) -> tuple[float, float]:
    """Return a stable physical-site identity, independent of visit suffixes."""

    return (round(stop.latitude, 6), round(stop.longitude, 6))


class _TravelTimes:
    def __init__(self, depots: Sequence[Depot], stops: Sequence[VaccinationStop], supplied: Mapping[object, float] | None, speed_kph: float) -> None:
        self._locations = {item.depot_id if isinstance(item, Depot) else item.stop_id: item for item in [*depots, *stops]}
        self._supplied = supplied or {}
        self._speed_kph = speed_kph
        self.used_fallback = False
        self.used_python_fallback = False

    def minutes(self, origin: str, destination: str) -> int:
        if origin == destination:
            return 0
        value = self._supplied.get((origin, destination), self._supplied.get(f"{origin}|{destination}"))
        if value is not None:
            if not math.isfinite(float(value)) or float(value) < 0:
                raise RoutingError(f"travel time for {origin!r} to {destination!r} must be finite and nonnegative")
            return max(0, math.ceil(float(value)))
        self.used_fallback = True
        first, second = self._locations[origin], self._locations[destination]
        return max(1, math.ceil(_haversine_km(first.latitude, first.longitude, second.latitude, second.longitude) / self._speed_kph * 60))


def _haversine_km(latitude_a: float, longitude_a: float, latitude_b: float, longitude_b: float) -> float:
    lat_a, lon_a, lat_b, lon_b = map(math.radians, (latitude_a, longitude_a, latitude_b, longitude_b))
    value = math.sin((lat_b - lat_a) / 2) ** 2 + math.cos(lat_a) * math.cos(lat_b) * math.sin((lon_b - lon_a) / 2) ** 2
    return EARTH_RADIUS_KM * 2 * math.asin(min(1.0, math.sqrt(value)))


def _validate_latlon(value: tuple[float, float], label: str) -> tuple[float, float]:
    try:
        latitude, longitude = float(value[0]), float(value[1])
    except (IndexError, TypeError, ValueError) as exc:
        raise RoutingError(f"{label} must be a (latitude, longitude) pair") from exc
    if not math.isfinite(latitude) or not math.isfinite(longitude) or not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise RoutingError(f"{label} has invalid latitude/longitude")
    return latitude, longitude


def _reconstruct_path(predecessor: Mapping[str, str], target: str) -> list[str]:
    path = [target]
    while path[-1] in predecessor:
        path.append(predecessor[path[-1]])
    path.reverse()
    return path


def _coerce_date(value: date | str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError) as exc:
        raise RoutingError("start_date must be an ISO date (YYYY-MM-DD) or datetime.date") from exc


def _validate_inputs(horizon_days: int, van_count: int, depots: Sequence[Depot], stops: Sequence[VaccinationStop], options: RoutingOptions) -> None:
    if isinstance(horizon_days, bool) or horizon_days < 1 or isinstance(van_count, bool) or van_count < 1:
        raise RoutingError("horizon_days and van_count must be positive integers")
    if not depots:
        raise RoutingError("at least one depot is required")
    if options.van_dose_capacity < 1 or options.daily_route_minutes < 1 or options.estimated_speed_kph <= 0 or options.solver_time_limit_seconds <= 0:
        raise RoutingError("van capacity, daily limit, speed, and solver time limit must be positive")
    ids: set[str] = set()
    for item in [*depots, *stops]:
        identifier = item.depot_id if isinstance(item, Depot) else item.stop_id
        if not identifier or identifier in ids:
            raise RoutingError("every depot and vaccination stop must have a unique nonempty ID")
        ids.add(identifier)
        if not math.isfinite(item.latitude) or not math.isfinite(item.longitude) or not -90 <= item.latitude <= 90 or not -180 <= item.longitude <= 180:
            raise RoutingError(f"{identifier!r} has invalid latitude/longitude")
        if isinstance(item, VaccinationStop) and (item.doses_required < 1 or item.service_minutes < 0):
            raise RoutingError(f"{identifier!r} must have positive doses_required and nonnegative service_minutes")
