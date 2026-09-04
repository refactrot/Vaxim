import csv
import gzip
import json
import random
import tempfile
import unittest
from pathlib import Path

from vaxim.preprocessing.data_downloader import DatasetDownloader
from vaxim.preprocessing.population_generator import (
    SyntheticPopulationGenerator,
    _SurveyDonor,
    _SyntheticAgent,
)


def polygon(west: float, south: float, east: float, north: float) -> dict:
    return {
        "type": "Polygon",
        "coordinates": [[
            [west, south],
            [east, south],
            [east, north],
            [west, north],
            [west, south],
        ]],
    }


def agent(agent_id: int, tract: str, income: str, *, worker: bool = False) -> _SyntheticAgent:
    donor = _SurveyDonor(
        source_id=agent_id,
        profile=("female", "other", "30-49", "no_bachelors", income),
        raw={"vaccine": agent_id % 2},
    )
    return _SyntheticAgent(agent_id, tract, donor, is_worker=worker)


class PopulationGeneratorTests(unittest.TestCase):
    def test_downloader_caches_tigerweb_tract_geojson(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            downloader._query_nominatim = lambda *args, **kwargs: [
                {"boundingbox": ["0", "2", "0", "2"]}
            ]

            def response(url: str) -> dict:
                if url.endswith("?f=json"):
                    return {
                        "layers": [
                            {"id": 2, "name": "Tribal Census Tracts"},
                            {"id": 6, "name": "Census Tracts"},
                        ]
                    }
                self.assertIn("/6/query?", url)
                return {
                    "type": "FeatureCollection",
                    "features": [
                        {
                            "type": "Feature",
                            "properties": {"GEOID": "53033000100"},
                            "geometry": polygon(0, 0, 1, 1),
                        }
                    ],
                }

            downloader._request_json = response
            path = downloader.download_census_tract_geometries(
                county="King County", state="WA"
            )
            self.assertTrue(path.is_file())
            self.assertIn("53033000100", path.read_text(encoding="utf-8"))

    def test_polygon_intersection_excludes_county_only_tracts(self) -> None:
        city = polygon(0, 0, 2, 2)
        self.assertTrue(
            SyntheticPopulationGenerator._geometries_intersect(
                city, polygon(1, 1, 3, 3)
            )
        )
        self.assertFalse(
            SyntheticPopulationGenerator._geometries_intersect(
                city, polygon(3, 3, 4, 4)
            )
        )

    def test_positive_area_overlap_excludes_boundary_only_contact(self) -> None:
        city = polygon(0, 0, 1, 1)
        neighbor = polygon(1, 0, 2, 1)
        partial = polygon(0.5, 0, 1.5, 1)
        self.assertTrue(
            SyntheticPopulationGenerator._geometries_intersect(city, neighbor)
        )
        self.assertFalse(
            SyntheticPopulationGenerator._geometries_overlap(city, neighbor)
        )
        self.assertTrue(
            SyntheticPopulationGenerator._geometries_overlap(city, partial)
        )

    def test_point_place_uses_nominatim_local_bounding_box(self) -> None:
        result = SyntheticPopulationGenerator._point_boundary_result(
            [
                {
                    "name": "Carbonate",
                    "geojson": {"type": "Point", "coordinates": [-107.3, 39.7]},
                    "boundingbox": ["39.68", "39.72", "-107.32", "-107.28"],
                }
            ],
            "Carbonate",
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["geojson"], polygon(-107.32, 39.68, -107.28, 39.72))

    def test_homes_use_capacity_limited_osm_units_calibrated_to_real_locations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            osm = root / "web" / "osm"
            osm.mkdir(parents=True)
            (osm / "King_County_WA_residential_buildings.osm.json").write_text(
                json.dumps(
                    {
                        "elements": [
                            {"type": "way", "id": 100, "nodes": [1, 2, 3, 4, 1],
                             "tags": {"building": "house"}},
                            {"type": "node", "id": 1, "lat": 0.2, "lon": 0.2},
                            {"type": "node", "id": 2, "lat": 0.2, "lon": 0.4},
                            {"type": "node", "id": 3, "lat": 0.4, "lon": 0.4},
                            {"type": "node", "id": 4, "lat": 0.4, "lon": 0.2},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            tract = "53033000100"
            agents = {tract: [agent(index, tract, "under_50000") for index in range(10)]}
            assigned, buildings_used = SyntheticPopulationGenerator(root)._assign_homes(
                agents,
                county="King County",
                state="WA",
                tract_geometries={tract: polygon(0, 0, 1, 1)},
                rng=random.Random(7),
            )
            self.assertEqual(assigned, 10)
            self.assertGreater(buildings_used, 1)
            self.assertTrue(any(
                person.home_source == "osm_inventory_calibrated_unit"
                for person in agents[tract]
            ))
            self.assertTrue(all(person.household_id.startswith("HH-53033000100-") for person in agents[tract]))
            self.assertTrue(all(abs(person.home_latitude - 0.3) < 1e-9 for person in agents[tract]))
            self.assertTrue(all(abs(person.home_longitude - 0.3) < 1e-9 for person in agents[tract]))

    def test_generic_building_yes_is_usable_unless_clearly_non_residential(self) -> None:
        self.assertTrue(SyntheticPopulationGenerator._is_residential_building(
            {"tags": {"building": "yes"}}
        ))
        self.assertFalse(SyntheticPopulationGenerator._is_residential_building(
            {"tags": {"building": "yes", "amenity": "school"}}
        ))

    def test_vaccination_assignment_matches_control_exactly(self) -> None:
        agents = [agent(index, "53033000100", "under_50000") for index in range(100)]
        target = SyntheticPopulationGenerator._assign_vaccination(
            agents, 0.86, random.Random(11)
        )
        self.assertEqual(target, 86)
        self.assertEqual(sum(person.vaccinated for person in agents), 86)

    def test_workplace_crosswalk_records_assignment_source(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lodes = root / "web" / "lodes" / "2019" / "WA"
            lodes.mkdir(parents=True)
            od_path = lodes / "wa_od_main_JT00_2019.csv.gz"
            with gzip.open(od_path, "wt", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output, fieldnames=["h_geocode", "w_geocode", "S000"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "h_geocode": "530330001001001",
                        "w_geocode": "530330010001001",
                        "S000": "10",
                    }
                )
                writer.writerow(
                    {
                        "h_geocode": "530339999991001",
                        "w_geocode": "530330020001001",
                        "S000": "8",
                    }
                )
            with gzip.open(
                lodes / "wa_xwalk.csv.gz", "wt", encoding="utf-8", newline=""
            ) as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=["tabblk2010", "blklatdd", "blklondd"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "tabblk2010": "530339999991001",
                        "blklatdd": "0.5",
                        "blklondd": "1.5",
                    }
                )

            first = "53033000100"
            second = "53033000200"
            third = "53033000300"
            agents = {
                first: [agent(1, first, "under_50000", worker=True)],
                second: [agent(2, second, "under_50000", worker=True)],
                third: [agent(3, third, "under_50000", worker=True)],
            }
            generator = SyntheticPopulationGenerator(root)
            assigned, year, sources = generator._assign_workplaces(
                agents,
                state="WA",
                county_fipses={"033"},
                tract_geometries={
                    first: polygon(0, 0, 1, 1),
                    second: polygon(1, 0, 2, 1),
                    third: polygon(0, 1, 1, 2),
                },
                rng=random.Random(3),
            )
            self.assertEqual((assigned, year), (3, 2019))
            self.assertEqual(sources["home_tract_flow"], 1)
            self.assertEqual(sources["crosswalk"], 1)
            self.assertEqual(sources["adjacent_tract_flow"], 1)
            self.assertEqual(agents[first][0].work_assignment_source, "home_tract_flow")
            self.assertEqual(agents[second][0].work_assignment_source, "crosswalk")
            self.assertEqual(
                agents[third][0].work_assignment_source, "adjacent_tract_flow"
            )

    def test_vaccination_loader_uses_adult_first_dose_metric(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            destination = root / "web" / "vaccination"
            destination.mkdir(parents=True)
            path = destination / "cdc_county_vaccination_WA_2021-12-30.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=[
                        "date",
                        "fips",
                        "administered_dose1_recip_18pluspop_pct",
                        "series_complete_18pluspop_pct",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "date": "2021-12-30T00:00:00.000",
                        "fips": "53033",
                        "administered_dose1_recip_18pluspop_pct": "93.2",
                        "series_complete_18pluspop_pct": "86.0",
                    }
                )
            rate, metric, date = SyntheticPopulationGenerator(
                root
            )._load_cdc_vaccination_rate("WA", "033")
            self.assertEqual(rate, 0.932)
            self.assertEqual(metric, "administered_dose1_recip_18pluspop_pct")
            self.assertEqual(date, "2021-12-30")

    def test_workplaces_keep_county_specific_flows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            lodes = root / "web" / "lodes" / "2019" / "VA"
            lodes.mkdir(parents=True)
            path = lodes / "va_od_main_JT00_2019.csv.gz"
            with gzip.open(path, "wt", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output, fieldnames=["h_geocode", "w_geocode", "S000"]
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "h_geocode": "510010001001001",
                        "w_geocode": "510010010001001",
                        "S000": "10",
                    }
                )
                writer.writerow(
                    {
                        "h_geocode": "510030002001001",
                        "w_geocode": "510030020001001",
                        "S000": "10",
                    }
                )
            first = "51001000100"
            second = "51003000200"
            agents = {
                first: [agent(1, first, "under_50000", worker=True)],
                second: [agent(2, second, "under_50000", worker=True)],
            }
            assigned, _, _ = SyntheticPopulationGenerator(root)._assign_workplaces(
                agents,
                state="VA",
                county_fipses={"001", "003"},
                tract_geometries={
                    first: polygon(0, 0, 1, 1),
                    second: polygon(2, 0, 3, 1),
                },
                rng=random.Random(4),
            )
            self.assertEqual(assigned, 2)
            self.assertEqual(agents[first][0].work_id, "LODES-510010010001001")
            self.assertEqual(agents[second][0].work_id, "LODES-510030020001001")


if __name__ == "__main__":
    unittest.main()
