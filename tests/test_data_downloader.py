from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaxim.preprocessing.data_downloader import DatasetDownloader


class RoadEdgeDownloadTests(unittest.TestCase):
    def test_overture_housing_downloads_county_bounded_buildings_and_addresses(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            downloader._query_nominatim = lambda *_args, **_kwargs: [  # type: ignore[method-assign]
                {"boundingbox": ["32.2", "32.6", "-90.5", "-90.1"]}
            ]
            calls: list[tuple[str, str]] = []

            def download(*, feature_type: str, bbox: str, destination: Path) -> None:
                calls.append((feature_type, bbox))
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text('{"type":"FeatureCollection","features":[]}', encoding="utf-8")

            downloader._download_overture_type = download  # type: ignore[method-assign]
            paths = downloader.download_overture_housing_locations(
                county="Hinds County", state="MS"
            )
            self.assertEqual(calls, [
                ("building", "-90.5,32.2,-90.1,32.6"),
                ("address", "-90.5,32.2,-90.1,32.6"),
            ])
            self.assertTrue(all(path.is_file() for path in paths.values()))

            downloader._download_overture_type = lambda **_kwargs: self.fail("should use cache")  # type: ignore[method-assign]
            self.assertEqual(
                downloader.download_overture_housing_locations(
                    county="Hinds County", state="MS"
                ),
                paths,
            )

    def test_residential_inventory_requests_all_buildings_and_versions_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            downloader._resolve_osm_boundary_filter = lambda *_args, **_kwargs: "(area:123)"  # type: ignore[method-assign]
            requested: list[str] = []

            def download(url: str, destination: Path, *, overwrite: bool) -> Path:
                requested.append(url)
                self.assertTrue(overwrite)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text('{"elements": []}', encoding="utf-8")
                return destination

            downloader._download = download  # type: ignore[method-assign]
            path = downloader.download_osm_residential_buildings(
                county="Example County", state="WA"
            )
            self.assertEqual(len(requested), 1)
            self.assertIn("way%5B%22building%22%5D", requested[0])
            self.assertIn("node%5B%22addr%3Ahousenumber%22%5D", requested[0])
            self.assertNotIn("%7E", requested[0])
            self.assertTrue(path.with_suffix(path.suffix + ".metadata.json").is_file())

            downloader._download = lambda *_args, **_kwargs: self.fail("should use versioned cache")  # type: ignore[method-assign]
            self.assertEqual(
                downloader.download_osm_residential_buildings(
                    county="Example County", state="WA"
                ),
                path,
            )

    def test_normalizes_two_way_and_one_way_osm_segments(self) -> None:
        payload = {
            "elements": [
                {"type": "node", "id": 1, "lat": 47.0, "lon": -122.0},
                {"type": "node", "id": 2, "lat": 47.0, "lon": -121.9},
                {"type": "node", "id": 3, "lat": 47.1, "lon": -121.9},
                {"type": "way", "id": 10, "nodes": [1, 2], "tags": {"highway": "residential", "name": "Two-way"}},
                {"type": "way", "id": 11, "nodes": [2, 3], "tags": {"highway": "primary", "oneway": "yes"}},
            ]
        }
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            downloader._query_nominatim = lambda *_args, **_kwargs: [{"boundingbox": ["46.9", "47.2", "-122.1", "-121.8"]}]  # type: ignore[method-assign]
            downloader._request_overpass_json = lambda _query: payload  # type: ignore[method-assign]
            output = downloader.download_osm_road_edges(county="Example County", state="WA")
            with Path(output).open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(rows), 3)
        self.assertEqual({(row["from_node_id"], row["to_node_id"]) for row in rows}, {("1", "2"), ("2", "1"), ("2", "3")})
        self.assertTrue(all(float(row["length_meters"]) > 0 for row in rows))
