from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from vaxim.deployment.optimizer import (
    Location,
    MobileVaccinationOptimizer,
    OptimizationResult,
    OptimizationError,
    build_distance_lookup,
    cluster_activity_locations,
    coverage_concentration,
    exclude_parking_near_healthcare,
    geodesic_distance_km,
    load_healthcare_locations,
    write_frontier_csv,
)
from vaxim.deployment.mua_optimizer import MuaPlacementInfeasibility, _distance, _homes_outside_healthcare_service, _select_and_snap_mua_clusters
from vaxim.deployment.visualizations import (
    generate_all_optimizer_maps,
    generate_optimizer_map,
    generate_pareto_frontier_plot,
)
from vaxim.preprocessing.data_downloader import DatasetDownloader


class MobileVanOptimizerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pois = {
            "a": Location("a", 0.0, 0.0),
            "b": Location("b", 0.1, 0.0),
            "c": Location("c", 1.0, 0.0),
        }
        self.optimizer = MobileVaccinationOptimizer(
            {"one": frozenset({"a"}), "two": frozenset({"b"}), "three": frozenset({"c"})},
            self.pois,
            {"west": Location("west", 0.1, 0.0, "West parking"), "east": Location("east", 1.0, 0.0, "East parking")},
            {"clinic": Location("clinic", 0.0, 0.0, "Clinic")},
        )

    def test_geodesic_distance_and_lookup(self) -> None:
        self.assertEqual(geodesic_distance_km(0, 0, 0, 0), 0)
        self.assertAlmostEqual(geodesic_distance_km(0, 0, 0.1, 0), 11.1195, places=3)
        self.assertEqual(build_distance_lookup({"a": [2.0, 1.0]}, {"b": [1.0]}), [1.0, 2.0])

    def test_geojson_county_polygon_converts_to_esri_rings(self) -> None:
        polygon = {
            "type": "Polygon",
            "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
        }
        self.assertEqual(
            DatasetDownloader._geojson_to_esri_polygon(polygon),
            {
                "rings": polygon["coordinates"],
                "spatialReference": {"wkid": 4326},
            },
        )
        self.assertIsNone(DatasetDownloader._geojson_to_esri_polygon({"type": "Point", "coordinates": [0, 0]}))

    def test_activity_clustering(self) -> None:
        centers, assignment = cluster_activity_locations(
            {"a": Location("a", 0, 0), "b": Location("b", 0.0005, 0), "c": Location("c", 1, 0)},
            radius_km=0.1,
        )
        self.assertEqual(len(centers), 2)
        self.assertEqual(assignment["a"], assignment["b"])
        self.assertNotEqual(assignment["a"], assignment["c"])

    def test_uses_spatial_index_after_clustering_exceeds_limit(self) -> None:
        optimizer = MobileVaccinationOptimizer(
            {"one": frozenset({"a"}), "two": frozenset({"b"})},
            {"a": Location("a", 0, 0), "b": Location("b", 1, 0)},
            {"west": Location("west", 0, 0), "east": Location("east", 1, 0)},
            {},
            max_distance_pairs=1,
            cluster_radius_km=0.001,
        )
        self.assertTrue(optimizer.uses_spatial_index)
        coverage, healthcare = optimizer.build_coverage_sets(0.01)
        self.assertEqual(healthcare, set())
        self.assertEqual(coverage[0], {"one"})
        self.assertEqual(coverage[1], {"two"})

    def test_can_disable_clustering_for_spatial_index(self) -> None:
        optimizer = MobileVaccinationOptimizer(
            {"one": frozenset({"a"}), "two": frozenset({"b"})},
            {"a": Location("a", 0, 0), "b": Location("b", 1, 0)},
            {"west": Location("west", 0, 0), "east": Location("east", 1, 0)},
            {},
            max_distance_pairs=1,
            enable_clustering=False,
        )
        self.assertTrue(optimizer.uses_spatial_index)
        self.assertIsNone(optimizer.cluster_radius_km)
        self.assertEqual(set(optimizer.poi_locations), {"a", "b"})

    def test_fixed_healthcare_and_minimum_radius(self) -> None:
        coverage, healthcare = self.optimizer.build_coverage_sets(0.0)
        self.assertEqual(healthcare, {"one"})
        self.assertEqual(coverage[0], {"two"})
        result = self.optimizer.find_min_radius(2)
        self.assertEqual(result.radius_km, 0.0)
        self.assertEqual({site.location_id for site in result.selected_sites}, {"west", "east"})
        self.assertEqual(result.covered_clients, 3)

    def test_existing_healthcare_excludes_nearby_parking_and_mua_home_demand(self) -> None:
        healthcare = {"clinic": Location("clinic", 0.0, 0.0)}
        parking = {
            "near": Location("near", 0.005, 0.0),
            "far": Location("far", 0.02, 0.0),
        }
        self.assertEqual(
            set(exclude_parking_near_healthcare(parking, healthcare)), {"far"},
        )
        homes = {
            "served": (Location("served", 0.01, 0.0), 3),
            "unserved": (Location("unserved", 0.1, 0.0), 2),
        }
        residual, served = _homes_outside_healthcare_service(
            homes, tuple(healthcare.values()), service_km=5.0,
        )
        self.assertEqual(served, 3)
        self.assertEqual(set(residual), {"unserved"})

    def test_school_based_healthcare_is_retained_for_maps_but_not_general_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "healthcare.csv"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("source_id", "name", "longitude", "latitude", "general_public"))
                writer.writeheader()
                writer.writerows((
                    {"source_id": "clinic", "name": "Community clinic", "longitude": 0, "latitude": 0, "general_public": "true"},
                    {"source_id": "school", "name": "School-based clinic", "longitude": 1, "latitude": 1, "general_public": "false"},
                ))
            self.assertEqual(set(load_healthcare_locations(source)), {"clinic"})
            self.assertEqual(set(load_healthcare_locations(source, include_limited_access=True)), {"clinic", "school"})

    def test_minimum_routine_van_separation_is_a_hard_constraint(self) -> None:
        optimizer = MobileVaccinationOptimizer(
            {"one": frozenset({"one"}), "two": frozenset({"two"})},
            {"one": Location("one", 0, 0), "two": Location("two", 0.005, 0)},
            {"one": Location("one", 0, 0), "two": Location("two", 0.005, 0)},
            {},
            min_van_separation_km=1.0,
        )
        with self.assertRaises(OptimizationError):
            optimizer.solve_set_cover(0.001)

    def test_minimum_mua_van_separation_uses_a_farther_candidate(self) -> None:
        geometry = {"type": "Polygon", "coordinates": [[[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]]}
        geometries = ((geometry, (-1.0, -1.0, 1.0, 1.0)),)
        clusters = (
            (Location("first", 0, 0), 2),
            (Location("second", 0.005, 0), 1),
        )
        parking = (
            Location("near-first", 0, 0),
            Location("near-second", 0.005, 0),
            Location("far-enough", 0.02, 0),
        )
        selected, _skipped = _select_and_snap_mua_clusters(
            clusters, 2, parking, geometries, min_van_separation_km=1.0,
        )
        self.assertGreaterEqual(_distance(selected[0], selected[1]), 1.0)

    def test_mua_matching_recovers_from_greedy_parking_conflict(self) -> None:
        geometry = {"type": "Polygon", "coordinates": [[[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]]}
        geometries = ((geometry, (-1.0, -1.0, 1.0, 1.0)),)
        # The high-weight cluster prefers ``shared`` but can also use ``far``.
        # The second cluster can use only ``shared``.  A greedy assignment
        # therefore fails, while a full one-to-one matching succeeds.
        clusters = (
            (Location("high-weight", 0, 0), 2),
            (Location("restricted", -0.01, 0), 1),
        )
        parking = (
            Location("shared", 0, 0),
            Location("far", 0.07, 0),
        )
        selected, _skipped = _select_and_snap_mua_clusters(
            clusters, 2, parking, geometries, min_van_separation_km=0,
        )
        self.assertEqual({site.location_id for site in selected}, {"shared", "far"})

    def test_mua_shortfall_exposes_feasible_sites_for_underfill_policy(self) -> None:
        geometry = {"type": "Polygon", "coordinates": [[[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]]}
        geometries = ((geometry, (-1.0, -1.0, 1.0, 1.0)),)
        clusters = ((Location("first", 0, 0), 2), (Location("second", -0.1, 0), 1))
        with self.assertRaises(MuaPlacementInfeasibility) as caught:
            _select_and_snap_mua_clusters(
                clusters, 2, (Location("only-site", 0, 0),), geometries, min_van_separation_km=0,
            )
        self.assertEqual(caught.exception.requested_vans, 2)
        self.assertEqual(caught.exception.maximum_feasible_vans, 1)
        self.assertEqual(caught.exception.reason, "INSUFFICIENT_MUA_PARKING_MATCHES")
        self.assertEqual(caught.exception.feasible_sites[0].location_id, "only-site")

    def test_local_coverage_refinement_uses_spare_vans_in_new_activity_areas(self) -> None:
        optimizer = MobileVaccinationOptimizer(
            {"west-client": frozenset({"west-poi"}), "east-client": frozenset({"east-poi"})},
            {"west-poi": Location("west-poi", 0, 0), "east-poi": Location("east-poi", 0.1, 0)},
            {"west-site": Location("west-site", 0, 0), "east-site": Location("east-site", 0.1, 0)},
            {},
        )
        base = optimizer.solve_set_cover(0.01, coverage_target=0.5)
        two_van_budget = OptimizationResult(
            2, base.radius_km, base.selected_sites, base.covered_clients,
            base.target_clients, base.healthcare_covered_clients, base.total_clients,
            base.solver_status,
        )
        refined = optimizer._refine_for_local_coverage(two_van_budget, 0.5, None)
        self.assertEqual({site.location_id for site in refined.selected_sites}, {"west-site", "east-site"})
        self.assertTrue(refined.solver_status.endswith("_LOCAL_EQUITY"))

    def test_partial_coverage_and_csv_map_export(self) -> None:
        result = self.optimizer.find_min_radius(0, coverage_target=1 / 3)
        self.assertEqual(result.radius_km, 0.0)
        self.assertEqual(result.selected_sites, ())
        concentration = coverage_concentration(result, self.optimizer)
        self.assertEqual(concentration["covered_clients"], 1)
        self.assertEqual(concentration["activity_pois_for_95pct_covered_clients"], 1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            frontier = write_frontier_csv([result], root / "frontier.csv")
            healthcare = root / "healthcare.csv"
            with healthcare.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("source_id", "name", "longitude", "latitude"))
                writer.writeheader(); writer.writerow({"source_id": "clinic", "name": "Clinic", "longitude": 0, "latitude": 0})
            page = generate_optimizer_map(frontier, healthcare, row_number=1)
            content = page.read_text(encoding="utf-8")
            self.assertIn(result.solution_id, content)
            self.assertIn("const legend=L.control", content)
            self.assertIn("legend.addTo(map);", content)
            self.assertTrue(generate_pareto_frontier_plot(frontier).is_file())
            self.assertEqual(len(generate_all_optimizer_maps(frontier, healthcare)), 1)


if __name__ == "__main__":
    unittest.main()
