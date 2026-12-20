from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vaxim.deployment import dual_optimizer
from vaxim.deployment.optimizer import (
    Location,
    MobileVaccinationOptimizer,
    OptimizationResult,
    OptimizationError,
    EPSILON_TRIANGLE_PROFILES,
    build_distance_lookup,
    cluster_activity_locations,
    coverage_concentration,
    exclude_parking_near_healthcare,
    geodesic_distance_km,
    load_healthcare_locations,
    write_frontier_csv,
    write_epsilon_triangle_csv,
)
from vaxim.deployment.mua_optimizer import MuaPlacementInfeasibility, NoAdditionalMuaPlacementNeeded, _distance, _homes_outside_healthcare_service, _select_and_snap_mua_clusters
from vaxim.deployment.dual_optimizer import optimize_split_fleet, split_fleet_budget, triangle_mua_fraction
from vaxim.deployment.terminal import MasterTerminal
from vaxim.deployment.scenario import Artifact, PlacementCandidate, Scenario
from vaxim.deployment.visualizations import (
    generate_all_optimizer_maps,
    generate_epsilon_triangle_map,
    generate_optimizer_map,
    generate_pareto_frontier_plot,
    generate_split_triangle_tradeoff_plots,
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

    def test_coverage_set_cache_preserves_mutable_return_values(self) -> None:
        coverage, healthcare = self.optimizer.build_coverage_sets(0.0)
        coverage[0].add("mutated")
        healthcare.add("mutated")
        repeated_coverage, repeated_healthcare = self.optimizer.build_coverage_sets(0.0)
        self.assertEqual(repeated_coverage[0], {"two"})
        self.assertEqual(repeated_healthcare, {"one"})

    def test_activity_level_coverage_matches_previous_client_scan(self) -> None:
        radius = 11.2
        coverage, healthcare = self.optimizer.build_coverage_sets(radius)
        expected_coverage = [set() for _site in self.optimizer.parking_sites]
        expected_healthcare = set()
        for client_id, activity_ids in self.optimizer.client_activities.items():
            for activity_id in activity_ids:
                for site_index, distance in enumerate(self.optimizer.parking_distances[activity_id]):
                    if distance <= radius + 1e-9:
                        expected_coverage[site_index].add(client_id)
                if any(distance <= radius + 1e-9 for distance in self.optimizer.healthcare_distances[activity_id]):
                    expected_healthcare.add(client_id)
                    break
        self.assertEqual(coverage, expected_coverage)
        self.assertEqual(healthcare, expected_healthcare)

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

    def test_epsilon_triangle_profiles_enforce_mua_and_fleet_constraints(self) -> None:
        desert_clients = frozenset({"two", "three"})
        direct, desert_covered = self.optimizer.solve_epsilon_constraints(
            0.01, coverage_target=2 / 3, desert_client_ids=desert_clients,
            desert_coverage_target=0.5, fleet_cap=1,
        )
        self.assertLessEqual(len(direct.selected_sites), 1)
        self.assertGreaterEqual(direct.covered_clients, 2)
        self.assertGreaterEqual(desert_covered, 1)
        results = self.optimizer.epsilon_triangle_frontier(
            desert_client_ids=desert_clients, k_min=1, k_max=3,
            coverage_min=1 / 3, coverage_max=1.0,
            desert_coverage_min=0.0, desert_coverage_max=1.0,
        )
        self.assertEqual(len(results), len(EPSILON_TRIANGLE_PROFILES))
        coverage_first = results[0]
        resource_first = results[-1]
        self.assertEqual(coverage_first.fleet_cap, 3)
        self.assertEqual(resource_first.fleet_cap, 1)
        self.assertIsNotNone(coverage_first.result)
        self.assertGreaterEqual(coverage_first.result.covered_clients, 3)
        with tempfile.TemporaryDirectory() as temporary:
            output = write_epsilon_triangle_csv(results, Path(temporary) / "triangle.csv")
            with output.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual({row["profile_id"] for row in rows}, {profile.profile_id for profile in EPSILON_TRIANGLE_PROFILES})
            healthcare = Path(temporary) / "healthcare.csv"
            with healthcare.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("source_id", "name", "longitude", "latitude"))
                writer.writeheader(); writer.writerow({"source_id": "clinic", "name": "Clinic", "longitude": 0, "latitude": 0})
            mua = Path(temporary) / "mua.geojson"
            mua.write_text(json.dumps({"type": "FeatureCollection", "features": [{
                "type": "Feature", "properties": {}, "geometry": {
                    "type": "Polygon", "coordinates": [[[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]]],
                },
            }]}), encoding="utf-8")
            boundary = Path(temporary) / "boundary.json"
            boundary.write_text(json.dumps([{"geojson": {
                "type": "Polygon", "coordinates": [[[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5], [-.5, -.5]]],
            }}]), encoding="utf-8")
            triangle_page = generate_epsilon_triangle_map(output, healthcare, mua_geojson=mua, county_boundary_json=boundary)
            content = triangle_page.read_text(encoding="utf-8")
            self.assertIn('id="triangle"', content)
            self.assertIn("setPointerCapture", content)
            self.assertIn("triangle_10", content)
            self.assertIn("@turf/turf", content)
            self.assertIn("turf.intersect(feature,county)", content)
            self.assertIn('class="legend-line"', content)
            self.assertIn("County boundary", content)
            self.assertIn('"location_id":1', content)
            self.assertIn("pinIcon(site.location_id)", content)

    def test_split_triangle_uses_service_edge_for_routine_mua_ratio(self) -> None:
        self.assertEqual(split_fleet_budget(6, 0), (6, 0))
        self.assertEqual(split_fleet_budget(6, 1), (0, 6))
        coverage, mixed, desert, resource = EPSILON_TRIANGLE_PROFILES[0], EPSILON_TRIANGLE_PROFILES[4], EPSILON_TRIANGLE_PROFILES[6], EPSILON_TRIANGLE_PROFILES[-1]
        self.assertEqual(triangle_mua_fraction(coverage), 0)
        self.assertEqual(triangle_mua_fraction(mixed), 0.5)
        self.assertEqual(triangle_mua_fraction(desert), 1)
        self.assertEqual(triangle_mua_fraction(resource), 0.5)

    def test_split_triangle_cli_renders_once_with_optional_county_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            boundary = root / "web" / "osm" / "Hinds_County_MS_boundary.json"
            boundary.parent.mkdir(parents=True)
            args = [
                "dual_optimizer", "--split-triangle-frontier", "--county", "Hinds County",
                "--state", "MS", "--trip-legs", "legs.csv", "--pois", "pois.csv",
                "--population", "population.csv", "--output-dir", str(root / "plans"),
                "--data-dir", str(root), "--k-min", "1", "--k-max", "2",
            ]
            frontier = root / "plans" / "split_triangle.csv"
            for has_boundary in (False, True):
                with self.subTest(has_boundary=has_boundary):
                    if has_boundary:
                        boundary.write_text("[]", encoding="utf-8")
                    with (
                        patch.object(sys, "argv", args),
                        patch.object(dual_optimizer, "optimize_split_fleet_triangle", return_value=frontier),
                        patch.object(dual_optimizer, "generate_epsilon_triangle_map") as generate_map,
                        patch.object(dual_optimizer, "generate_split_triangle_tradeoff_plots", return_value={}),
                    ):
                        dual_optimizer.main()
                    generate_map.assert_called_once_with(
                        frontier,
                        root / "web" / "osm" / "Hinds_County_MS_healthcare_locations.csv",
                        mua_geojson=root / "web" / "hrsa" / "Hinds_County_MS_mua.geojson",
                        county_boundary_json=boundary if has_boundary else None,
                    )

    def test_split_fleet_reassigns_no_incremental_mua_vans_to_routine_access(self) -> None:
        routine_budgets: list[int] = []

        def fake_routine_optimizer(*, output_csv: str | Path, k_min: int, **_kwargs: object) -> tuple[Path, Path, Path]:
            routine_budgets.append(k_min)
            output = Path(output_csv)
            with output.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("solution_id", "budget", "radius_km", "mobile_van_count", "site_id", "longitude", "latitude"))
                writer.writeheader()
                writer.writerow({"solution_id": f"routine_k{k_min}", "budget": k_min, "radius_km": 1, "mobile_van_count": k_min, "site_id": "routine-site", "longitude": 0, "latitude": 0})
            return output, output, output

        with tempfile.TemporaryDirectory() as temporary:
            with patch("vaxim.deployment.dual_optimizer.run_optimizer", side_effect=fake_routine_optimizer), patch(
                "vaxim.deployment.dual_optimizer.optimize_mua_frontier",
                side_effect=NoAdditionalMuaPlacementNeeded(total_residents=37_930, service_km=5),
            ):
                paths = optimize_split_fleet(
                    county="Example County", state="EX", trip_legs_csv="legs.csv", poi_csv="pois.csv",
                    population_csv="population.csv", output_dir=temporary, total_van_budget=3,
                    mua_van_fraction=1 / 3,
                )
            allocation = json.loads(paths["allocation"].read_text(encoding="utf-8"))
            with paths["mua"].open(newline="", encoding="utf-8") as handle:
                mua_row = next(csv.DictReader(handle))

        self.assertEqual(routine_budgets, [2, 3])
        self.assertEqual(allocation["routine_van_budget"], 3)
        self.assertEqual(allocation["mua_vans_reassigned_to_routine"], 1)
        self.assertEqual(allocation["mua_allocation_status"], "NO_INCREMENTAL_MUA_NEED")
        self.assertEqual(mua_row["mobile_van_count"], "0")

    def test_split_triangle_tradeoff_plots(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "split_triangle.csv"
            with source.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=("profile_id", "fleet_cap", "routine_radius_km", "routine_coverage_target", "mua_radius_km", "mua_coverage_target"))
                writer.writeheader()
                writer.writerows((
                    {"profile_id": "triangle_01", "fleet_cap": 6, "routine_radius_km": 2.5, "routine_coverage_target": .99, "mua_radius_km": 5.0, "mua_coverage_target": .95},
                    {"profile_id": "triangle_05", "fleet_cap": 4, "routine_radius_km": 3.0, "routine_coverage_target": .99, "mua_radius_km": 3.5, "mua_coverage_target": .95},
                ))
            plots = generate_split_triangle_tradeoff_plots(source)
            self.assertEqual(len(plots), 3)
            self.assertTrue(all(path.is_file() for path in plots.values()))

    def test_common_uptake_phrasings_start_the_single_abm_workflow(self) -> None:
        for message in (
            "run the simulation",
            "run the ABM",
            "simulate uptake",
            "rank the popularity of each site",
        ):
            self.assertTrue(MasterTerminal._natural_abm_setup_requested(message))

    def test_completed_integrated_uptake_answers_popularity_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            summary = Path(temporary) / "vaccination_uptake_summary.json"
            summary.write_text(json.dumps({
                "metrics": {
                    "vaccinated": {"mean": 9},
                    "unmet_capacity": {"mean": 0},
                    "no_visit": {"mean": 4},
                },
                "outlets": [
                    {"outlet_id": "site_b", "label": "Beta Pharmacy"},
                    {"outlet_id": "site_a", "label": "Alpha Library"},
                ],
                "site_arrivals": {
                    "site_a": {"vaccinated": 6},
                    "site_b": {"vaccinated": 3},
                },
            }), encoding="utf-8")
            scenario = Scenario(selected_candidate_id="triangle_01")
            scenario.add_candidate(PlacementCandidate(
                id="triangle_01", source="triangle", title="triangle_01",
                site_ids=["site_a", "site_b"],
            ))
            scenario.add_artifact(Artifact(
                kind="uptake_simulation", producer="test",
                paths={"uptake_summary": str(summary)},
            ))

            answer = MasterTerminal._abm_site_answer(
                "how does vaccine uptake look, then rank the popularity of each site?", scenario,
            )

            self.assertIsNotNone(answer)
            self.assertIn("1. Location 1; 2. Location 2", answer)
            self.assertIn("relative simulated pattern", answer)

    def test_demographic_answer_reports_every_requested_group_and_tract_id(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            summary = Path(temporary) / "vaccination_uptake_summary.json"
            summary.write_text(json.dumps({
                "metrics": {"vaccinated": {"mean": 9}, "unmet_capacity": {"mean": 0}, "no_visit": {"mean": 4}},
                "site_arrivals": {},
                "vaccinations_by_demographic": {
                    "tract_geoid": {"28049010700": 8},
                    "age_group": {"30-49": 6},
                    "race_ethnicity": {"black_non_hispanic": 7},
                },
                "campaign_uptake_rate_by_demographic": {
                    "tract_geoid": {"28049010700": 0.4},
                    "age_group": {"30-49": 0.5},
                    "race_ethnicity": {"black_non_hispanic": 0.6},
                },
            }), encoding="utf-8")
            scenario = Scenario(selected_candidate_id="triangle_01")
            scenario.add_artifact(Artifact(kind="uptake_simulation", producer="test", paths={"uptake_summary": str(summary)}))

            answer = MasterTerminal._abm_site_answer(
                "Summarize the strongest tract, age-group, and race/ethnicity access patterns.", scenario,
            )

            self.assertIn("Census tract 28049010700", answer)
            self.assertIn("30-49", answer)
            self.assertIn("black non hispanic", answer)
            self.assertEqual(answer.count("modeled campaign uptake rate"), 3)


if __name__ == "__main__":
    unittest.main()
