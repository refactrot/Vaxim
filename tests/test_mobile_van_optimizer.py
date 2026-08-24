from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from vaxim.deployment.optimizer import (
    Location,
    MobileVaccinationOptimizer,
    build_distance_lookup,
    cluster_activity_locations,
    coverage_concentration,
    geodesic_distance_km,
    write_frontier_csv,
)
from vaxim.deployment.visualizations import (
    generate_all_optimizer_maps,
    generate_optimizer_map,
    generate_pareto_frontier_plot,
)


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
