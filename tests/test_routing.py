from __future__ import annotations

import csv
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from vaxim.routing import Depot, NoPathError, RoutingError, RoutingOptions, VaccinationStop, plan_routes, shortest_path


@unittest.skipUnless(__import__("importlib").util.find_spec("ortools"), "OR-Tools is not installed")
class RoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.depots = (Depot("north", 47.61, -122.34), Depot("south", 47.50, -122.30))
        self.options = RoutingOptions(van_dose_capacity=10, daily_route_minutes=180, solver_time_limit_seconds=1)

    def test_schedules_refill_delimited_trips(self) -> None:
        stops = (
            VaccinationStop("a", 47.61, -122.33, 6, 15),
            VaccinationStop("b", 47.62, -122.32, 6, 15),
            VaccinationStop("c", 47.50, -122.31, 4, 15),
        )
        plan = plan_routes("2026-09-01", 2, 1, self.depots, stops, self.options)
        self.assertEqual(set(plan.scheduled_stop_ids), {"a", "b", "c"})
        self.assertFalse(plan.unscheduled_stops)
        self.assertGreaterEqual(len(plan.trips), 2)
        for trip in plan.trips:
            self.assertLessEqual(trip.doses_delivered, 10)
            self.assertLessEqual(trip.total_minutes, 180)
            self.assertIn(trip.depot_id, {"north", "south"})

    def test_returns_partial_result_for_excess_demand(self) -> None:
        stops = (VaccinationStop("too-large", 47.61, -122.33, 11, 15),)
        plan = plan_routes("2026-09-01", 1, 1, self.depots, stops, self.options)
        self.assertEqual(plan.solver_status, "PARTIAL")
        self.assertEqual(plan.unscheduled_stops[0].reason, "demand exceeds van dose capacity")

    def test_does_not_assign_two_vans_to_the_same_physical_site_on_one_day(self) -> None:
        stops = (
            VaccinationStop("site#visit-001", 47.61, -122.33, 10, 15),
            VaccinationStop("site#visit-002", 47.61, -122.33, 10, 15),
        )
        plan = plan_routes("2026-09-01", 2, 2, self.depots, stops, self.options)
        self.assertEqual(len(plan.trips), 2)
        self.assertEqual({trip.date for trip in plan.trips}, {plan.start_date, plan.start_date.fromordinal(plan.start_date.toordinal() + 1)})

    def test_uses_a_complete_supplied_travel_matrix(self) -> None:
        stop = VaccinationStop("a", 47.61, -122.33, 2, 15)
        matrix = {
            "north|a": 9, "a|north": 8,
            "south|a": 20, "a|south": 20,
        }
        plan = plan_routes("2026-09-01", 1, 1, self.depots, (stop,), self.options, travel_minutes=matrix)
        self.assertEqual(plan.travel_time_source, "provided matrix")
        self.assertEqual(plan.trips[0].depot_id, "north")
        self.assertEqual(plan.trips[0].travel_minutes, 17)

    def test_windows_application_control_block_uses_python_route_ordering(self) -> None:
        import builtins

        original_import = builtins.__import__

        class PolicyBlock(OSError):
            winerror = 4551

        def blocked_import(name, *args, **kwargs):
            if name == "ortools.constraint_solver":
                raise PolicyBlock("An Application Control policy has blocked this file")
            return original_import(name, *args, **kwargs)

        stops = (
            VaccinationStop("a", 47.61, -122.33, 2, 10),
            VaccinationStop("b", 47.61, -122.32, 2, 10),
        )
        matrix = {
            "north|a": 5, "north|b": 8, "a|b": 2, "b|a": 9,
            "a|north": 4, "b|north": 3,
        }
        with patch("builtins.__import__", side_effect=blocked_import):
            plan = plan_routes("2026-09-01", 1, 1, self.depots[:1], stops, self.options, travel_minutes=matrix)
        self.assertEqual(plan.ordering_method, "PYTHON")
        self.assertEqual(plan.solver_status, "FEASIBLE_PYTHON")
        self.assertEqual([stop.stop_id for stop in plan.trips[0].stops], ["a", "b"])
        self.assertEqual(plan.trips[0].travel_minutes, 10)

    def test_missing_ortools_uses_python_route_ordering(self) -> None:
        import builtins

        original_import = builtins.__import__

        def missing_import(name, *args, **kwargs):
            if name == "ortools.constraint_solver":
                raise ImportError("OR-Tools is not installed")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=missing_import):
            plan = plan_routes(
                "2026-09-01", 1, 1, self.depots[:1],
                (VaccinationStop("a", 47.61, -122.33, 2, 10),), self.options,
            )
        self.assertEqual(plan.ordering_method, "PYTHON")
        self.assertEqual(plan.scheduled_stop_ids, ("a",))

    def test_unrelated_native_load_failure_is_not_hidden(self) -> None:
        import builtins

        original_import = builtins.__import__

        def broken_import(name, *args, **kwargs):
            if name == "ortools.constraint_solver":
                raise OSError("unrelated native load failure")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=broken_import):
            with self.assertRaisesRegex(OSError, "unrelated native load failure"):
                plan_routes(
                    "2026-09-01", 1, 1, self.depots[:1],
                    (VaccinationStop("a", 47.61, -122.33, 2, 10),), self.options,
                )

    def test_rejects_invalid_coordinates(self) -> None:
        with self.assertRaises(RoutingError):
            plan_routes("2026-09-01", 1, 1, (Depot("bad", 100, 0),), (), self.options)

    def test_a_star_returns_shortest_directed_node_path(self) -> None:
        fields = ("from_node_id", "to_node_id", "from_latitude", "from_longitude", "to_latitude", "to_longitude", "length_meters")
        rows = (
            {"from_node_id": "a", "to_node_id": "b", "from_latitude": 0, "from_longitude": 0, "to_latitude": 0, "to_longitude": 1, "length_meters": 100},
            {"from_node_id": "b", "to_node_id": "d", "from_latitude": 0, "from_longitude": 1, "to_latitude": 1, "to_longitude": 1, "length_meters": 100},
            {"from_node_id": "a", "to_node_id": "c", "from_latitude": 0, "from_longitude": 0, "to_latitude": 1, "to_longitude": 0, "length_meters": 10},
            {"from_node_id": "c", "to_node_id": "d", "from_latitude": 1, "from_longitude": 0, "to_latitude": 1, "to_longitude": 1, "length_meters": 10},
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "edges.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader(); writer.writerows(rows)
            self.assertEqual(shortest_path(path, (0.01, 0.01), (0.99, 0.99)), ["a", "c", "d"])
            with self.assertRaises(NoPathError):
                shortest_path(path, (0.99, 0.99), (0.01, 0.01))
