from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from vaxim.preprocessing.data_downloader import DatasetDownloader


class RoadEdgeDownloadTests(unittest.TestCase):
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
