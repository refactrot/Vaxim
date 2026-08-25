from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path


def _load_visualizations_module():
    # Route-map generation does not use Matplotlib; provide a tiny stand-in so
    # this focused test does not require the plot-rendering dependency.
    matplotlib = types.ModuleType("matplotlib")
    matplotlib.use = lambda *_args, **_kwargs: None  # type: ignore[attr-defined]
    pyplot = types.ModuleType("matplotlib.pyplot")
    sys.modules.setdefault("matplotlib", matplotlib)
    sys.modules.setdefault("matplotlib.pyplot", pyplot)
    source = Path(__file__).parents[1] / "vaxim" / "deployment" / "visualizations.py"
    spec = importlib.util.spec_from_file_location("vaxim_route_map_test", source)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RouteVisualizationTests(unittest.TestCase):
    def test_writes_numbered_a_star_route_map(self) -> None:
        visualizations = _load_visualizations_module()
        fields = ("from_node_id", "to_node_id", "from_latitude", "from_longitude", "to_latitude", "to_longitude", "length_meters")
        edges = (
            {"from_node_id": "d", "to_node_id": "a", "from_latitude": 0, "from_longitude": 0, "to_latitude": 0, "to_longitude": 1, "length_meters": 100},
            {"from_node_id": "a", "to_node_id": "d", "from_latitude": 0, "from_longitude": 1, "to_latitude": 0, "to_longitude": 0, "length_meters": 100},
            {"from_node_id": "d", "to_node_id": "e", "from_latitude": 0, "from_longitude": 0, "to_latitude": 0, "to_longitude": 2, "length_meters": 200},
            {"from_node_id": "e", "to_node_id": "d", "from_latitude": 0, "from_longitude": 2, "to_latitude": 0, "to_longitude": 0, "length_meters": 200},
        )
        schedule = {"trips": [
            {"date": "2026-09-01", "van_id": "van-1", "trip_number": 1, "depot_id": "depot:d", "travel_minutes": 10, "service_minutes": 20, "stops": [{"stop_id": "stop:a#visit-001", "latitude": 0, "longitude": 1, "doses_delivered": 5, "service_minutes": 20}]},
            {"date": "2026-09-01", "van_id": "van-1", "trip_number": 2, "depot_id": "depot:e", "travel_minutes": 10, "service_minutes": 20, "stops": [{"stop_id": "stop:a#visit-002", "latitude": 0, "longitude": 1, "doses_delivered": 5, "service_minutes": 20}]},
        ]}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            edge_csv, health_csv, schedule_json, output = root / "edges.csv", root / "health.csv", root / "schedule.json", root / "routes.html"
            with edge_csv.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(edges)
            health_csv.write_text("source_id,latitude,longitude,name\nd,0,0,Depot D\ne,0,2,Depot E\n", encoding="utf-8")
            schedule_json.write_text(json.dumps(schedule), encoding="utf-8")
            visualizations.generate_vaccination_route_map(schedule_json, edge_csv, health_csv, output_path=output)
            page = output.read_text(encoding="utf-8")
        self.assertIn('"van_id":"van-1"', page)
        self.assertIn("L.polyline(route.segments", page)
        self.assertIn("[[0.0,0.0],[0.0,2.0]]", page)  # d -> e inter-trip repositioning leg
        self.assertIn("function staggerStop(stop)", page)
        self.assertIn("L.marker(staggerStop(stop)", page)
        self.assertIn("line.on('mouseover'", page)
        self.assertIn("const routeLines=[],routeStops=[]", page)
        self.assertIn(".addTo(stops).bindPopup", page)
        self.assertIn("map.removeLayer(other)", page)
        self.assertIn('"kind":"depot_start"', page)
        self.assertIn('"kind":"depot_return"', page)
        self.assertIn("Start at depot", page)
        self.assertIn("Return to depot", page)
        self.assertIn("https://www.google.com/maps/dir/?", page)
        self.assertIn("<summary>Google Maps directions", page)
        self.assertIn("${esc(trip.date)}", page)
        self.assertIn("Click a route for its full schedule", page)
