from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
import sys
from typing import Mapping
from unittest.mock import patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vaxim.preprocessing.data_downloader import DatasetDownloader, DownloadError
from vaxim.progress import reporting_to


class RoadEdgeDownloadTests(unittest.TestCase):
    def test_overpass_uses_independent_mirror_after_primary_failure(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            calls: list[str] = []

            def request(endpoint: str, **_kwargs):
                calls.append(endpoint)
                if endpoint == downloader.OVERPASS_URLS[0]:
                    raise DownloadError("primary overloaded")
                return {"elements": []}

            downloader._request_json = request  # type: ignore[method-assign]
            self.assertEqual(downloader._request_overpass_json("node(1);out;"), {"elements": []})

        self.assertEqual(calls, list(DatasetDownloader.OVERPASS_URLS[:2]))

    def test_rate_limited_request_waits_before_retrying(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary, retries=2)
            rate_limited = HTTPError("https://example.test", 429, "Too Many Requests", None, None)
            with patch("vaxim.preprocessing.data_downloader.urlopen", side_effect=[rate_limited, URLError("offline")]), \
                 patch("vaxim.preprocessing.data_downloader.time.sleep") as sleep:
                with self.assertRaises(DownloadError):
                    downloader._request_json("https://example.test")

        sleep.assert_called_once_with(DatasetDownloader.OVERPASS_RATE_LIMIT_COOLDOWN_SECONDS)

    def test_mobility_catalog_repair_reuses_activity_download_without_nhts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            activity = Path(temporary) / "activity.osm.json"
            activity.write_text('{"elements": []}', encoding="utf-8")
            downloader.download_osm_activity_locations = lambda **_kwargs: activity  # type: ignore[method-assign]
            with patch("vaxim.mobility.weekly_trip_assignment.build_poi_catalog") as build:
                def write_catalog(_activity: Path, destination: Path) -> None:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_text("poi_id,category,longitude,latitude\n", encoding="utf-8")
                build.side_effect = write_catalog
                catalog = downloader.download_mobility_poi_catalog(county="Example County", state="WA")
            self.assertTrue(catalog.is_file())
            self.assertEqual(catalog.name, "Example_County_WA_pois.csv")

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

    def test_overture_housing_reports_each_indeterminate_export_stage(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            downloader._query_nominatim = lambda *_args, **_kwargs: [  # type: ignore[method-assign]
                {"boundingbox": ["32.2", "32.6", "-90.5", "-90.1"]}
            ]

            def download(*, destination: Path, **_kwargs) -> None:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text('{"type":"FeatureCollection","features":[]}', encoding="utf-8")

            downloader._download_overture_type = download  # type: ignore[method-assign]
            events = []
            with reporting_to(lambda label, current, total: events.append((label, current, total))):
                downloader.download_overture_housing_locations(county="Hinds County", state="MS")

        self.assertEqual(events, [
            ("Downloading Overture building inventory", None, None),
            ("Downloading Overture address inventory", None, None),
        ])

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

    def test_overture_housing_falls_back_to_osm_when_native_client_is_unavailable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            fallback = Path(temporary) / "fallback.osm.json"
            downloader.download_overture_housing_locations = lambda **_kwargs: (_ for _ in ()).throw(  # type: ignore[method-assign]
                DownloadError("PyArrow dataset extension was blocked")
            )
            downloader.download_osm_residential_buildings = lambda **_kwargs: fallback  # type: ignore[method-assign]

            self.assertEqual(
                downloader._download_housing_locations_with_fallback(
                    county="Hinds County", state="MS", overwrite=False
                ),
                fallback,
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


class HrsaMuaDownloadTests(unittest.TestCase):
    BOUNDARY = {
        "type": "Polygon",
        "coordinates": [[
            [-90.7, 32.0], [-90.0, 32.0], [-90.0, 32.6],
            [-90.7, 32.6], [-90.7, 32.0],
        ]],
    }

    def test_arcgis_error_uses_snapshot_fallback_and_normalizes_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            downloader._query_nominatim = lambda *_args, **_kwargs: [  # type: ignore[method-assign]
                {"geojson": self.BOUNDARY}
            ]
            calls: list[tuple[str, Mapping[str, str]]] = []

            def request(url: str, *, form: Mapping[str, str], **_kwargs):
                calls.append((url, form))
                if url == downloader.HRSA_MUA_PERIMETER_URL:
                    return {"error": {"code": 400, "message": "Unable to complete operation."}}
                return {
                    "type": "FeatureCollection",
                    "features": [{
                        "type": "Feature",
                        "geometry": self.BOUNDARY,
                        "properties": {
                            "MuaSrcID": "01831",
                            "MuaSvcArNM": "Hinds Service Area",
                            "MuaDgnTypD": "Medically Underserved Area",
                            "MuaStatD": "Designated",
                            "MuaDgnDT": 123,
                            "MuaUpdDt": 456,
                        },
                    }],
                }

            downloader._request_json = request  # type: ignore[method-assign]
            path = downloader.download_hrsa_mua_polygons(
                county="Hinds County", state="MS"
            )
            payload = json.loads(path.read_text(encoding="utf-8"))

        self.assertEqual([url for url, _form in calls], [
            DatasetDownloader.HRSA_MUA_PERIMETER_URL,
            DatasetDownloader.HRSA_MUA_FALLBACK_URL,
        ])
        self.assertEqual(calls[1][1]["where"], "PriStFips='28' AND MuaStatD='Designated'")
        self.assertTrue(payload["source_is_fallback"])
        self.assertEqual(payload["source_snapshot_date"], "2025-12-02")
        self.assertTrue(payload["query_succeeded"])
        self.assertEqual(payload["features"][0]["properties"], {
            "SOURCE_ID": "01831",
            "SERVICE_AREA_NAME": "Hinds Service Area",
            "DESIGNATION_TYPE_DESCRIPTION": "Medically Underserved Area",
            "STATUS_DESCRIPTION": "Designated",
            "DESIGNATION_DT": 123,
            "UPDATE_DT": 456,
        })

    def test_old_empty_cache_is_refreshed_but_confirmed_empty_cache_is_reused(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            destination = Path(temporary) / "web" / "hrsa" / "Hinds_County_MS_mua.geojson"
            destination.parent.mkdir(parents=True)
            destination.write_text(
                json.dumps({"type": "FeatureCollection", "features": []}),
                encoding="utf-8",
            )
            downloader._query_nominatim = lambda *_args, **_kwargs: [  # type: ignore[method-assign]
                {"geojson": self.BOUNDARY}
            ]
            requests = 0

            def request(_url: str, **_kwargs):
                nonlocal requests
                requests += 1
                return {"type": "FeatureCollection", "features": []}

            downloader._request_json = request  # type: ignore[method-assign]
            downloader.download_hrsa_mua_polygons(county="Hinds County", state="MS")
            downloader._request_json = lambda *_args, **_kwargs: self.fail("should reuse cache")  # type: ignore[method-assign]
            downloader.download_hrsa_mua_polygons(county="Hinds County", state="MS")
            payload = json.loads(destination.read_text(encoding="utf-8"))

        self.assertEqual(requests, 1)
        self.assertTrue(payload["query_succeeded"])

    def test_arcgis_errors_from_both_sources_are_not_cached(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            downloader = DatasetDownloader(temporary)
            downloader._query_nominatim = lambda *_args, **_kwargs: [  # type: ignore[method-assign]
                {"geojson": self.BOUNDARY}
            ]
            downloader._request_json = lambda *_args, **_kwargs: {  # type: ignore[method-assign]
                "error": {"code": 500, "message": "Error performing query operation"}
            }
            with self.assertRaisesRegex(DownloadError, "snapshot fallback ArcGIS error 500"):
                downloader.download_hrsa_mua_polygons(county="Hinds County", state="MS")
            destination = Path(temporary) / "web" / "hrsa" / "Hinds_County_MS_mua.geojson"
            self.assertFalse(destination.exists())
