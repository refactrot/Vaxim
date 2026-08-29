from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from vaxim.progress import reporting_to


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
    def test_writes_location_id_a_star_route_map(self) -> None:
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
            progress_events = []
            with reporting_to(lambda label, current, total: progress_events.append((label, current, total))):
                visualizations.generate_vaccination_route_map(schedule_json, edge_csv, health_csv, output_path=output)
            page = output.read_text(encoding="utf-8")
        self.assertEqual(progress_events[0], ("Routes", 0, 2))
        self.assertEqual(progress_events[-1], ("Routes", 2, 2))
        self.assertIn('"van_id":"van-1"', page)
        self.assertIn("L.polyline(route.segments", page)
        self.assertIn("[[0.0,0.0],[0.0,2.0]]", page)  # d -> e inter-trip repositioning leg
        self.assertIn('"kind":"depot_start"', page)
        self.assertIn('"kind":"depot_return"', page)
        self.assertIn('"number":0', page)
        self.assertIn('"number":1', page)
        self.assertIn('id="animation-mode"', page)
        self.assertIn('.mode-toggle{display:none!important}', page)
        self.assertIn("get('embed')==='workspace')modeToggle.hidden=true", page)
        self.assertIn('id="timeline"', page)
        self.assertIn('value="480" aria-label="Scrubbable campaign timeline"', page)
        self.assertIn('id="previous-day"', page)
        self.assertIn('id="next-day"', page)
        self.assertIn('id="speed"', page)
        self.assertIn('id="skip-night"', page)
        self.assertIn('Skip night (1 hr)', page)
        self.assertIn('function sliderMinute(actual)', page)
        self.assertIn('function overnightWindows()', page)
        self.assertIn('function separateCoincidentVans(position,occupied)', page)
        self.assertIn('"kind":"travel"', page)
        self.assertIn('"kind":"reposition"', page)
        self.assertIn('"kind":"dwell"', page)
        self.assertIn('"start":0,"end":480.0,"kind":"dwell"', page)
        self.assertIn('"end":1440,"kind":"dwell"', page)
        self.assertIn('"at_depot":true', page)
        self.assertIn('"start":480.0,"end":485.0', page)
        self.assertIn('id="timeline-start"', page)
        self.assertIn('slider.max=Math.max(0,sliderMinute(data.dates.length*1440-1))', page)
        self.assertIn('function currentTime()', page)
        self.assertIn("function isolateVan(vanId)", page)
        self.assertIn('Isolate van', page)
        self.assertIn("function vanIcon(color,atDepot=false)", page)
        self.assertIn("At depot", page)
        self.assertIn("Relocating to depot", page)
        self.assertIn("let event=activeEvent(entry.route);if(!event)", page)
        self.assertIn("Google Maps directions", page)
        self.assertIn("https://www.google.com/maps/dir/?", page)
        self.assertIn("line.on('mouseover'", page)
        self.assertIn("mapRouteLayers", page)
        self.assertIn("map.removeLayer(staticRoutes)", page)
