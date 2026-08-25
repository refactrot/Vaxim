"""Publication-quality diagnostics for completed Vaxim mobility assignments."""
from __future__ import annotations

import csv
import html
import json
import re
from pathlib import Path
from typing import Iterable

import matplotlib
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vaxim.mobility.weekly_validation import validate_weekly_assignment
from vaxim.routing import NoPathError, load_road_graph


_HEX_COLOR = re.compile(r"^#?[0-9a-fA-F]{6}$")


def tint_picture(picture: str | Path | Image.Image, hex_code: str) -> Image.Image:
    """Return a PNG image tinted with ``hex_code`` while preserving its alpha.

    ``picture`` may be a PNG path or an already-open Pillow image.  The input
    image is not modified; the caller receives a new RGBA image.
    """

    if not isinstance(hex_code, str) or not _HEX_COLOR.fullmatch(hex_code):
        raise ValueError("hex_code must be a six-digit hexadecimal color, e.g. '#175cd3'")
    color = f"#{hex_code.lstrip('#')}"

    if isinstance(picture, Image.Image):
        image = picture.copy()
    else:
        path = Path(picture)
        if path.suffix.lower() != ".png":
            raise ValueError("picture must be a PNG file")
        with Image.open(path) as source:
            if source.format != "PNG":
                raise ValueError("picture must be a PNG file")
            image = source.copy()

    rgba = image.convert("RGBA")
    tinted = ImageOps.colorize(rgba.convert("L"), black="#000000", white=color)
    tinted.putalpha(rgba.getchannel("A"))
    return tinted


def generate_optimizer_map(
    frontier_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    row_number: int = 1,
    output_path: str | Path | None = None,
    mua_geojson: str | Path | None = None,
) -> Path:
    """Write a Leaflet HTML map for the solution represented by a CSV row.

    ``row_number`` is one-based among data rows (not including the header). All
    rows with that selected row's ``solution_id`` are rendered together.
    """

    frontier = Path(frontier_csv)
    healthcare = Path(healthcare_csv)
    if not frontier.is_file():
        raise FileNotFoundError(f"Optimizer frontier CSV was not found: {frontier}")
    if not healthcare.is_file():
        raise FileNotFoundError(f"Healthcare CSV was not found: {healthcare}")
    if row_number < 1:
        raise ValueError("row_number must be at least 1")
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        frontier_rows = list(csv.DictReader(handle))
    if row_number > len(frontier_rows):
        raise IndexError(f"Optimizer frontier has {len(frontier_rows)} data rows; cannot select row {row_number}")
    selected_row = frontier_rows[row_number - 1]
    solution_id = selected_row.get("solution_id")
    selected_sites = [row for row in frontier_rows if row.get("solution_id") == solution_id and row.get("row_type") == "mobile_van"]
    with healthcare.open(newline="", encoding="utf-8-sig") as handle:
        healthcare_rows = list(csv.DictReader(handle))
    def valid_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
        valid: list[dict[str, str]] = []
        for row in rows:
            try:
                float(row["latitude"]); float(row["longitude"])
            except (KeyError, TypeError, ValueError):
                continue
            valid.append(row)
        return valid
    selected_sites, healthcare_rows = valid_rows(selected_sites), valid_rows(healthcare_rows)
    all_locations = selected_sites + healthcare_rows
    if not all_locations:
        raise ValueError("The selected solution and healthcare inventory contain no mappable coordinates")
    center_lat = sum(float(row["latitude"]) for row in all_locations) / len(all_locations)
    center_lon = sum(float(row["longitude"]) for row in all_locations) / len(all_locations)
    radius_m = float(selected_row.get("radius_km") or 0) * 1000
    output = Path(output_path) if output_path else frontier.with_name(f"{solution_id}_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    markers: list[str] = []
    for row in healthcare_rows:
        label = html.escape(row.get("name") or row.get("source_id") or "Healthcare location")
        markers.append(f"L.circleMarker([{float(row['latitude'])}, {float(row['longitude'])}], {{radius: 5, color: '#18794e', fillOpacity: 0.8}}).addTo(map).bindPopup('<b>Existing healthcare</b><br>{label}');")
    for row in selected_sites:
        label = html.escape(row.get("site_name") or row.get("site_id") or "Parking location")
        latitude, longitude = float(row["latitude"]), float(row["longitude"])
        markers.append(f"L.marker([{latitude}, {longitude}], {{title: '{label}'}}).addTo(map).bindPopup('<b>Mobile vaccination van</b><br>{label}');")
        markers.append(f"L.circle([{latitude}, {longitude}], {{radius: {radius_m:.3f}, color: '#b42318', fillColor: '#f04438', fillOpacity: 0.08, weight: 1}}).addTo(map);")
    title = html.escape(solution_id or "optimizer solution")
    mua_script = ""
    mua_legend = ""
    if mua_geojson is not None:
        mua_path = Path(mua_geojson)
        if not mua_path.is_file():
            raise FileNotFoundError(f"MUA GeoJSON was not found: {mua_path}")
        with mua_path.open(encoding="utf-8") as handle:
            mua_data = json.load(handle)
        if mua_data.get("type") != "FeatureCollection":
            raise ValueError("MUA GeoJSON must be a FeatureCollection")
        mua_count = len(mua_data.get("features", []))
        if mua_count:
            mua_json = json.dumps(mua_data, separators=(",", ":")).replace("</", "<\\/")
            mua_script = f"""const muaLayer=L.geoJSON({mua_json},{{style:{{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:0.18}},onEachFeature:(feature,layer)=>{{const p=feature.properties||{{}};layer.bindPopup('<b>HRSA MUA/P designation</b><br>'+String(p.SERVICE_AREA_NAME||p.SOURCE_ID||'Designation'));}}}}).addTo(map);"""
            mua_legend = "<br>Purple overlay: HRSA MUA/P designation"
    output.write_text(f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>Mobile vaccination vans - {title}</title>
<link rel=\"stylesheet\" href=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.css\"><style>body{{margin:0;font-family:system-ui,sans-serif}}#map{{height:100vh}}.legend{{background:#fff;padding:8px;border-radius:4px}}</style></head>
<body><div id=\"map\"></div><script src=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.js\"></script><script>
const map=L.map('map').setView([{center_lat:.7f},{center_lon:.7f}],11);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);
{mua_script}
{''.join(markers)}
const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const d=L.DomUtil.create('div','legend');d.innerHTML='<b>{title}</b><br>Green: existing healthcare<br>Pin/red circle: mobile van and radius{mua_legend}';return d;}};legend.addTo(map);
</script></body></html>""", encoding="utf-8")
    return output


def generate_pareto_frontier_plot(
    frontier_csv: str | Path,
    *,
    output_path: str | Path | None = None,
) -> Path:
    """Write a PNG showing the optimized radius for every fleet-budget cap."""

    frontier = Path(frontier_csv)
    if not frontier.is_file():
        raise FileNotFoundError(f"Optimizer frontier CSV was not found: {frontier}")
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    by_solution: dict[str, dict[str, str]] = {}
    for row in rows:
        solution_id = row.get("solution_id")
        if solution_id:
            by_solution.setdefault(solution_id, row)
    if not by_solution:
        raise ValueError(f"Optimizer frontier CSV has no solution rows: {frontier}")
    solutions = sorted(by_solution.values(), key=lambda row: int(row["budget"]))
    budgets = [int(row["budget"]) for row in solutions]
    radii = [float(row["radius_km"]) for row in solutions]
    selected = [int(row["mobile_van_count"]) for row in solutions]
    # Keep sensitivity-scenario charts separate when their CSVs share an
    # output directory.  The baseline name remains the documented default.
    image = Path(output_path) if output_path else frontier.with_suffix(".png")
    image.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    axis.plot(budgets, radii, color="#b42318", marker="o", linewidth=2)
    for budget, radius, vans in zip(budgets, radii, selected):
        axis.annotate(f"{vans} selected", (budget, radius), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
    axis.set_title("Mobile Vaccination-Van Pareto Frontier")
    axis.set_xlabel("Mobile-van budget cap")
    axis.set_ylabel("Minimum routine-path radius (km)")
    axis.set_xticks(budgets)
    axis.grid(axis="y", alpha=0.3)
    figure.savefig(image, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return image


def generate_all_optimizer_maps(
    frontier_csv: str | Path,
    healthcare_csv: str | Path,
) -> list[Path]:
    """Generate one map for every unique ``solution_id`` in a frontier CSV."""

    frontier = Path(frontier_csv)
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    first_rows: dict[str, int] = {}
    for row_number, row in enumerate(rows, 1):
        solution_id = row.get("solution_id")
        if solution_id:
            first_rows.setdefault(solution_id, row_number)
    return [generate_optimizer_map(frontier, healthcare_csv, row_number=row_number) for row_number in first_rows.values()]


def generate_optimizer_slider_map(
    frontier_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    output_path: str | Path | None = None,
) -> Path:
    """Write one slider-controlled baseline map spanning every frontier budget."""

    frontier, healthcare = Path(frontier_csv), Path(healthcare_csv)
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    with healthcare.open(newline="", encoding="utf-8-sig") as handle:
        health = [row for row in csv.DictReader(handle) if row.get("latitude") and row.get("longitude")]
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row.get("solution_id"):
            grouped.setdefault(row["solution_id"], []).append(row)
    solutions: dict[int, dict[str, object]] = {}
    for solution_rows in grouped.values():
        common = solution_rows[0]
        try:
            budget = int(common["budget"])
            radius_m = float(common.get("radius_km") or 0) * 1000
        except (KeyError, ValueError):
            continue
        sites = [
            {"lat": float(row["latitude"]), "lon": float(row["longitude"]), "id": row.get("site_name") or row.get("site_id") or "Parking location"}
            for row in solution_rows
            if row.get("row_type") == "mobile_van" and row.get("latitude") and row.get("longitude")
        ]
        solutions[budget] = {"sites": sites, "radius": radius_m, "selected": int(common.get("mobile_van_count") or len(sites))}
    if not solutions:
        raise ValueError(f"Optimizer frontier CSV has no valid solutions: {frontier}")
    points = [{"lat": float(row["latitude"]), "lon": float(row["longitude"])} for row in health]
    for solution in solutions.values():
        points.extend(solution["sites"])
    if not points:
        raise ValueError("The optimizer frontier and healthcare inventory contain no mappable coordinates")
    center = (sum(point["lat"] for point in points) / len(points), sum(point["lon"] for point in points) / len(points))
    payload = json.dumps({"solutions": solutions, "health": health}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else frontier.with_name(f"{frontier.stem}_slider_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mobile-van Pareto frontier</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#controls{{height:58px;padding:8px 16px;box-sizing:border-box;background:#fff;position:relative;z-index:2}}#map{{height:calc(100vh - 58px)}}.van-pin{{background:transparent;border:0}}.legend{{background:#fff;padding:8px}}</style></head><body><div id="controls"><b>Mobile-van budget: <span id="value"></span></b><input id="slider" type="range" min="0" max="{len(solutions)-1}" value="0" step="1" style="width:280px"><span id="detail"></span></div><div id="map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>const data={payload},ks=Object.keys(data.solutions).map(Number).sort((a,b)=>a-b),map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{{radius:4,color:'#18794e',fillOpacity:.8}}).addTo(map).bindPopup('Existing healthcare'));const vans=L.layerGroup().addTo(map),s=document.getElementById('slider'),v=document.getElementById('value'),d=document.getElementById('detail');function pinIcon(){{const svg='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({{className:'van-pin',html:svg,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]}})}}function draw(){{const z=data.solutions[ks[s.value]];v.textContent='k='+ks[s.value];d.textContent=' — '+z.selected+' selected, radius '+(z.radius/1000).toFixed(3)+' km';vans.clearLayers();z.sites.forEach(x=>{{L.marker([x.lat,x.lon],{{icon:pinIcon()}}).addTo(vans).bindPopup('Mobile vaccination van: '+x.id);L.circle([x.lat,x.lon],{{radius:z.radius,color:'#175cd3',fillColor:'#175cd3',fillOpacity:.08,weight:1}}).addTo(vans)}})}}s.oninput=draw;draw();const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const box=L.DomUtil.create('div','legend');box.innerHTML='Green: existing healthcare<br>Blue pin/circle: mobile van and optimized radius';return box}};legend.addTo(map);</script></body></html>''', encoding="utf-8")
    return output


def generate_optimizer_visualizations(frontier_csv: str | Path, healthcare_csv: str | Path) -> dict[str, object]:
    """Generate the Pareto PNG and all distinct solution maps for a run."""

    chart = generate_pareto_frontier_plot(frontier_csv)
    maps = generate_all_optimizer_maps(frontier_csv, healthcare_csv)
    slider_map = generate_optimizer_slider_map(frontier_csv, healthcare_csv)
    return {"pareto_chart": chart, "maps": maps, "slider_map": slider_map}


def generate_split_fleet_slider_map(split_fleet_dir: str | Path, healthcare_csv: str | Path, *, mua_geojson: str | Path | None = None, county_boundary_json: str | Path | None = None, output_path: str | Path | None = None, budgets: Iterable[int] | None = None) -> Path:
    """Write one slider-controlled map for the requested total-budget solutions."""
    root, healthcare = Path(split_fleet_dir), Path(healthcare_csv)
    requested_budgets = set(budgets) if budgets is not None else None
    with healthcare.open(newline="", encoding="utf-8-sig") as handle: health = [row for row in csv.DictReader(handle) if row.get("longitude") and row.get("latitude")]
    solutions: dict[int, dict[str, object]] = {}
    for folder in root.glob("total_k*"):
        try: budget = int(folder.name.removeprefix("total_k"))
        except ValueError: continue
        if requested_budgets is not None and budget not in requested_budgets:
            continue
        def rows(name: str) -> list[dict[str, str]]:
            path = folder / name
            if not path.is_file(): return []
            with path.open(newline="", encoding="utf-8-sig") as handle: return list(csv.DictReader(handle))
        routine, mua = rows("routine_van_solution.csv"), rows("mua_van_solution.csv")
        def sites(rows: list[dict[str, str]]) -> list[dict[str, object]]:
            return [{"lat": float(row["latitude"]), "lon": float(row["longitude"]), "id": row.get("site_id", ""), "radius": float(row.get("radius_km") or 0) * 1000} for row in rows if row.get("latitude") and row.get("longitude")]
        routine_sites, mua_sites = sites(routine), sites(mua)
        # Ignore a folder left behind by an interrupted optimization rather than
        # presenting an empty budget as a valid slider choice.
        if routine_sites or mua_sites:
            solutions[budget] = {"routine": routine_sites, "mua": mua_sites}
    if not solutions: raise ValueError(f"No total_k* split-fleet solutions found in {root}")
    mua_data: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson and Path(mua_geojson).is_file(): mua_data = json.loads(Path(mua_geojson).read_text(encoding="utf-8"))
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records and isinstance(records[0], dict):
            boundary = records[0].get("geojson")
    all_points = [{"lat": float(row["latitude"]), "lon": float(row["longitude"])} for row in health]
    for value in solutions.values(): all_points.extend(value["routine"] + value["mua"])
    if not all_points: raise ValueError("No mappable healthcare or van locations")
    center = (sum(p["lat"] for p in all_points) / len(all_points), sum(p["lon"] for p in all_points) / len(all_points))
    payload = json.dumps({"solutions": solutions, "health": health, "mua": mua_data, "boundary": boundary}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else root / "split_fleet_map.html"; output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Split-fleet mobile vans</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#controls{{height:58px;padding:8px 16px;box-sizing:border-box;background:#fff;position:relative;z-index:2}}#map{{height:calc(100vh - 58px)}}.van-pin{{background:transparent;border:0}}.legend{{background:#fff;padding:8px}}</style></head><body><div id="controls"><b>Total fleet budget: <span id="value"></span></b><input id="slider" type="range" min="0" max="{len(solutions)-1}" value="0" step="1" style="width:280px"></div><div id="map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data={payload},ks=Object.keys(data.solutions).map(Number).sort((a,b)=>a-b),map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);const muaLayer=L.geoJSON(null,{{style:{{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}}}).addTo(map);if(data.boundary){{const county={{type:'Feature',properties:{{}},geometry:data.boundary}};data.mua.features.forEach(feature=>{{try{{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}}catch(error){{console.warn('Unable to clip MUA feature',error)}}}});L.geoJSON(data.boundary,{{style:{{color:'#000',weight:3,fillOpacity:0}}}}).addTo(map)}}else muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{{radius:4,color:'#18794e',fillOpacity:.8}}).addTo(map).bindPopup('Existing healthcare'));const vans=L.layerGroup().addTo(map),s=document.getElementById('slider'),v=document.getElementById('value');function pinIcon(color){{const svg='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="'+color+'" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({{className:'van-pin',html:svg,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]}})}}function draw(){{v.textContent='k='+ks[s.value];vans.clearLayers();const z=data.solutions[ks[s.value]];z.routine.forEach(x=>L.marker([x.lat,x.lon],{{icon:pinIcon('#175cd3')}}).addTo(vans).bindPopup('Routine van: '+x.id));z.mua.forEach(x=>L.marker([x.lat,x.lon],{{icon:pinIcon('#c21f30')}}).addTo(vans).bindPopup('MUA van: '+x.id))}}s.oninput=draw;draw();const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const d=L.DomUtil.create('div','legend');d.innerHTML='Purple: MUA/P within county<br>Black: county boundary<br>Green: healthcare<br>Blue pin: routine van<br>Red pin: MUA van';return d}};legend.addTo(map);</script></body></html>''',encoding="utf-8")
    return output


def generate_vaccination_route_map(
    schedule_json: str | Path,
    road_edges_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    mua_geojson: str | Path | None = None,
    county_boundary_json: str | Path | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """Write a static Leaflet map of scheduled vans over A*-derived road paths.

    Each route leg follows the ordered OSM nodes returned by
    :class:`vaxim.routing.RoadGraph`; a disconnected directed edge raises
    ``NoPathError`` instead of silently drawing a straight line.
    """

    schedule_path, edge_path, healthcare_path = Path(schedule_json), Path(road_edges_csv), Path(healthcare_csv)
    for path, label in ((schedule_path, "schedule JSON"), (edge_path, "road edge CSV"), (healthcare_path, "healthcare CSV")):
        if not path.is_file():
            raise FileNotFoundError(f"{label} was not found: {path}")
    try:
        schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse schedule JSON: {schedule_path}") from exc
    trips = schedule.get("trips") if isinstance(schedule, dict) else None
    if not isinstance(trips, list) or not trips:
        raise ValueError("schedule JSON contains no trips")
    with healthcare_path.open(newline="", encoding="utf-8-sig") as handle:
        healthcare = [row for row in csv.DictReader(handle) if row.get("latitude") and row.get("longitude")]
    depots: dict[str, tuple[float, float]] = {}
    for row in healthcare:
        source_id = (row.get("source_id") or "").strip()
        if source_id:
            depots[f"depot:{source_id}"] = (float(row["latitude"]), float(row["longitude"]))
    graph = load_road_graph(edge_path)
    routes: dict[str, dict[str, object]] = {}
    all_points: list[dict[str, float]] = []
    for raw_trip in sorted(trips, key=lambda item: (str(item.get("date", "")), str(item.get("van_id", "")), int(item.get("trip_number", 0)))):
        if not isinstance(raw_trip, dict):
            raise ValueError("schedule JSON trips must be objects")
        van_id, depot_id = str(raw_trip.get("van_id", "")), str(raw_trip.get("depot_id", ""))
        if not van_id or depot_id not in depots:
            raise ValueError(f"Trip has no usable van/depot reference: {raw_trip!r}")
        stops = raw_trip.get("stops")
        if not isinstance(stops, list) or not stops:
            continue
        route = routes.setdefault(
            van_id,
            {"van_id": van_id, "segments": [], "stops": [], "trips": [], "last_depot_id": None},
        )
        visit_stops: list[dict[str, object]] = []
        for stop in stops:
            if not isinstance(stop, dict):
                raise ValueError(f"Trip for {van_id} contains an invalid stop")
            try:
                visit_stops.append({
                    "id": str(stop["stop_id"]), "lat": float(stop["latitude"]), "lon": float(stop["longitude"]),
                    "doses": int(stop.get("doses_delivered", 0)), "service_minutes": int(stop.get("service_minutes", 0)),
                })
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Trip for {van_id} contains an invalid stop") from exc
        # A van may refill at a different depot before its next trip.  Include
        # that repositioning leg so the displayed route is continuous in the
        # same order as the van's schedule.
        previous_depot_id = route["last_depot_id"]
        if isinstance(previous_depot_id, str) and previous_depot_id != depot_id:
            origin, destination = depots[previous_depot_id], depots[depot_id]
            try:
                node_ids, _meters = graph.shortest_path(origin, destination)
            except NoPathError as exc:
                raise NoPathError(
                    f"{van_id} has no directed A* repositioning path from {origin} to {destination}"
                ) from exc
            route["segments"].append([[graph.nodes[node_id][0], graph.nodes[node_id][1]] for node_id in node_ids])

        points = [depots[depot_id], *((stop["lat"], stop["lon"]) for stop in visit_stops), depots[depot_id]]
        for origin, destination in zip(points, points[1:]):
            try:
                node_ids, _meters = graph.shortest_path(origin, destination)
            except NoPathError as exc:
                raise NoPathError(f"{van_id} has no directed A* path from {origin} to {destination}") from exc
            route["segments"].append([[graph.nodes[node_id][0], graph.nodes[node_id][1]] for node_id in node_ids])
        route["stops"].append({
            "id": depot_id, "lat": depots[depot_id][0], "lon": depots[depot_id][1],
            "number": len(route["stops"]) + 1, "kind": "depot_start",
        })
        stop_offset = len(route["stops"])
        for number, stop in enumerate(visit_stops, stop_offset + 1):
            route["stops"].append({**stop, "number": number})
            all_points.append({"lat": stop["lat"], "lon": stop["lon"]})
        route["trips"].append({
            "date": str(raw_trip.get("date", "")), "trip_number": int(raw_trip.get("trip_number", 0)),
            "depot_id": depot_id, "depot_lat": depots[depot_id][0], "depot_lon": depots[depot_id][1],
            "stops": visit_stops,
            "travel_minutes": int(raw_trip.get("travel_minutes", 0)), "service_minutes": int(raw_trip.get("service_minutes", 0)),
        })
        route["stops"].append({
            "id": depot_id, "lat": depots[depot_id][0], "lon": depots[depot_id][1],
            "number": len(route["stops"]) + 1, "kind": "depot_return",
        })
        route["last_depot_id"] = depot_id
        all_points.append({"lat": depots[depot_id][0], "lon": depots[depot_id][1]})
    if not routes:
        raise ValueError("schedule JSON has no trips with stops")
    mua_data: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson and Path(mua_geojson).is_file():
        mua_data = json.loads(Path(mua_geojson).read_text(encoding="utf-8"))
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records and isinstance(records[0], dict):
            boundary = records[0].get("geojson")
    center = (sum(point["lat"] for point in all_points) / len(all_points), sum(point["lon"] for point in all_points) / len(all_points))
    payload = json.dumps({"routes": list(routes.values()), "health": healthcare, "mua": mua_data, "boundary": boundary}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else schedule_path.with_name("vaccination_route_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    """
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Vaccination van routes</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#map{{height:100vh}}.van-pin{{background:transparent;border:0}}.legend{{background:#fff;padding:8px;line-height:1.35}.schedule-popup{{max-height:280px;overflow:auto;min-width:260px}}.schedule-popup ol{{padding-left:22px;margin:4px 0}}</style></head><body><div id="map" aria-label="Vaccination van routes map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data={payload},map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);const esc=x=>String(x).replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));const color=i=>`hsl(${{(i*137.508)%360}},72%,42%)`;const muaLayer=L.geoJSON(null,{{style:{{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}}}).addTo(map);if(data.boundary){{const county={{type:'Feature',properties:{{}},geometry:data.boundary}};data.mua.features.forEach(feature=>{{try{{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}}catch(error){{console.warn('Unable to clip MUA feature',error)}}}});L.geoJSON(data.boundary,{{style:{{color:'#000',weight:3,fillOpacity:0}}}}).addTo(map)}}else muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{{radius:3,color:'#18794e',fillOpacity:.75}}).addTo(map).bindPopup('Healthcare/depot: '+esc(x.name||x.source_id)));function pin(number,tint){{const svg=`<svg width="32" height="44" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${{tint}}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6.2" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700" fill="#111">${{number}}</text></svg>`;return L.divIcon({{className:'van-pin',html:svg,iconSize:[32,44],iconAnchor:[16,44],popupAnchor:[0,-38]}})}}function popup(route){{let body=`<div class="schedule-popup"><b>${{esc(route.van_id)}}</b>`;route.trips.forEach(trip=>{{body+=`<hr><b>${{esc(trip.date)}} · Trip ${{trip.trip_number}}</b><br>Depot: ${{esc(trip.depot_id)}}<br>${{trip.travel_minutes}} travel min · ${{trip.service_minutes}} service min<ol>`;trip.stops.forEach(stop=>{{body+=`<li>${{esc(stop.id)}} — ${{stop.doses}} doses</li>`}});body+='</ol>'}});return body+'</div>'}}data.routes.forEach((route,index)=>{{const tint=color(index),line=L.polyline(route.segments,{{color:tint,weight:5,opacity:.82}}).addTo(map).bindPopup(popup(route));line.on('click',()=>line.openPopup());route.stops.forEach(stop=>L.marker([stop.lat,stop.lon],{{icon:pin(stop.number,tint)}}).addTo(map).bindPopup(`<b>${{esc(route.van_id)}} · Stop ${{stop.number}}</b><br>${{esc(stop.id)}}<br>${{stop.doses}} doses`))}});const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const box=L.DomUtil.create('div','legend');box.innerHTML='<b>Vaccination routes</b><br>Colored line/pin: van route and ordered stop<br>Green: healthcare/depot<br>Purple: MUA/P<br>Black: county boundary<br>Click a route for its full schedule';return box}};legend.addTo(map);</script></body></html>''',encoding="utf-8")
    """
    document = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Vaccination van routes</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{margin:0;font-family:system-ui}#map{height:100vh}.van-pin{background:transparent;border:0}.legend{background:#fff;padding:8px;line-height:1.35}.schedule-popup{max-height:280px;overflow:auto;min-width:260px}.schedule-popup ol{padding-left:22px;margin:4px 0}</style></head><body><div id="map" aria-label="Vaccination van routes map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const color=i=>`hsl(${(i*137.508)%360},72%,42%)`;const muaLayer=L.geoJSON(null,{style:{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}).addTo(map);if(data.boundary){const county={type:'Feature',properties:{},geometry:data.boundary};data.mua.features.forEach(feature=>{try{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}catch(error){console.warn('Unable to clip MUA feature',error)}});L.geoJSON(data.boundary,{style:{color:'#000',weight:3,fillOpacity:0}}).addTo(map)}else muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{radius:3,color:'#18794e',fillOpacity:.75}).addTo(map).bindPopup('Healthcare/depot: '+esc(x.name||x.source_id)));function pin(number,tint){const svg=`<svg width="32" height="44" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${tint}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6.2" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700" fill="#111">${number}</text></svg>`;return L.divIcon({className:'van-pin',html:svg,iconSize:[32,44],iconAnchor:[16,44],popupAnchor:[0,-38]})}function popup(route){let body=`<div class="schedule-popup"><b>${esc(route.van_id)}</b>`;route.trips.forEach(trip=>{body+=`<hr><b>${esc(trip.date)} · Trip ${trip.trip_number}</b><br>Depot: ${esc(trip.depot_id)}<br>${trip.travel_minutes} travel min · ${trip.service_minutes} service min<ol>`;trip.stops.forEach(stop=>{body+=`<li>${esc(stop.id)} — ${stop.doses} doses</li>`});body+='</ol>'});return body+'</div>'}data.routes.forEach((route,index)=>{const tint=color(index),line=L.polyline(route.segments,{color:tint,weight:5,opacity:.82}).addTo(map).bindPopup(popup(route));line.on('click',()=>line.openPopup());route.stops.forEach(stop=>L.marker([stop.lat,stop.lon],{icon:pin(stop.number,tint)}).addTo(map).bindPopup(`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>${esc(stop.id)}<br>${stop.doses} doses`))});const legend=L.control({position:'bottomleft'});legend.onAdd=()=>{const box=L.DomUtil.create('div','legend');box.innerHTML='<b>Vaccination routes</b><br>Colored line/pin: van route and ordered stop<br>Green: healthcare/depot<br>Purple: MUA/P<br>Black: county boundary<br>Click a route for its full schedule';return box};legend.addTo(map);</script></body></html>'''
    document = document.replace(
        "data.routes.forEach(",
        "const routeLines=[],routeStops=[];const pinOffsets=new Map();function staggerStop(stop){const key=`${stop.lat.toFixed(7)},${stop.lon.toFixed(7)}`;const occurrence=pinOffsets.get(key)||0;pinOffsets.set(key,occurrence+1);if(!occurrence)return [stop.lat,stop.lon];const angle=occurrence*2.399963229728653;const radius=.00012*Math.ceil(occurrence/6);return [stop.lat+Math.sin(angle)*radius,stop.lon+Math.cos(angle)*radius/Math.max(.2,Math.cos(stop.lat*Math.PI/180))]}data.routes.forEach(",
    )
    document = document.replace("L.marker([stop.lat,stop.lon],", "L.marker(staggerStop(stop),")
    document = document.replace(
        "data.routes.forEach((route,index)=>{const tint=color(index),line=",
        "data.routes.forEach((route,index)=>{const tint=color(index),stops=L.layerGroup().addTo(map),line=",
    )
    document = document.replace(".addTo(map).bindPopup(`<b>${esc(route.van_id)} · Stop", ".addTo(stops).bindPopup(`<b>${esc(route.van_id)} · Stop")
    document = document.replace(
        "function popup(route){",
        "function mapsUrl(trip){const depot=`${trip.depot_lat},${trip.depot_lon}`,waypoints=trip.stops.map(stop=>`${stop.lat},${stop.lon}`).join('|'),params=new URLSearchParams({api:'1',origin:depot,destination:depot,travelmode:'driving'});if(waypoints)params.set('waypoints',waypoints);return `https://www.google.com/maps/dir/?${params}`}function popup(route){",
    )
    document = document.replace(
        "function popup(route){let body=`<div class=\"schedule-popup\"><b>${esc(route.van_id)}</b>`;",
        "function popup(route){let body=`<div class=\"schedule-popup\"><b>${esc(route.van_id)}</b>`;body+=`<details><summary>Google Maps directions (${route.trips.length} trips)</summary><ol>`+route.trips.map(trip=>`<li><a href=\"${esc(mapsUrl(trip))}\" target=\"_blank\" rel=\"noopener\">${esc(trip.date)} · Trip ${trip.trip_number}</a></li>`).join('')+'</ol></details>';",
    )
    document = document.replace(
        "{icon:pin(stop.number,tint)}).addTo(stops).bindPopup(`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>${esc(stop.id)}<br>${stop.doses} doses`)",
        "{icon:pin(stop.number,tint)}).addTo(stops).bindPopup(stop.kind==='depot_return'?`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>Return to depot: ${esc(stop.id)}`:stop.kind==='depot_start'?`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>Start at depot: ${esc(stop.id)}`:`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>${esc(stop.id)}<br>${stop.doses} doses`)",
    )
    document = document.replace(
        "Colored line/pin: van route and ordered stop<br>Green: healthcare/depot",
        "Colored line/pin: van route and ordered stop, including depot starts and returns<br>Green: healthcare/depot",
    )
    document = document.replace(
        "line.on('click',()=>line.openPopup());",
        "routeLines.push(line);routeStops.push(stops);line.on('click',()=>line.openPopup());line.on('mouseover',()=>{routeLines.forEach(other=>other.setStyle({opacity:other===line ? .82 : 0}));routeStops.forEach(other=>{if(other!==stops&&map.hasLayer(other))map.removeLayer(other)})});line.on('mouseout',()=>{routeLines.forEach(other=>other.setStyle({opacity:.82}));routeStops.forEach(other=>{if(!map.hasLayer(other))other.addTo(map)})});",
    )
    output.write_text(document.replace("__PAYLOAD__", payload).replace("__LAT__", f"{center[0]:.6f}").replace("__LON__", f"{center[1]:.6f}"), encoding="utf-8")
    return output


def generate_nhts_mobility_validation(
    finished_chains_csv: str | Path,
    *,
    nhts_persons_csv: str | Path,
    nhts_trips_csv: str | Path,
    cbsa: str,
    output_path: str | Path | None = None,
    trip_legs_csv: str | Path | None = None,
    top_chains: int = 10,
) -> Path:
    """Write the four-panel weighted-NHTS validation PNG for a completed run.

    ``finished_chains_csv`` is the scheduler's ``weekly_trip_chains.csv``.
    Its sibling ``weekly_trip_legs.csv`` is used automatically unless supplied.
    A JSON copy of the calculated comparison is written alongside the PNG for
    audit and reuse.
    """
    chains = Path(finished_chains_csv)
    if not chains.is_file():
        raise FileNotFoundError(f"Completed chain CSV was not found: {chains}")
    legs = Path(trip_legs_csv) if trip_legs_csv else chains.with_name("weekly_trip_legs.csv")
    if not legs.is_file():
        raise FileNotFoundError(f"Trip-leg CSV was not found: {legs}")
    if top_chains < 1:
        raise ValueError("top_chains must be at least 1")

    image = Path(output_path) if output_path else chains.with_name("nhts_mobility_validation.png")
    image.parent.mkdir(parents=True, exist_ok=True)
    comparison = validate_weekly_assignment(
        chains,
        legs,
        nhts_persons_csv,
        nhts_trips_csv,
        cbsa=cbsa,
        output_path=image.with_suffix(".json"),
        top_chains=top_chains,
    )
    categories = comparison["categories"]
    bins = comparison["trip_count_bins"]
    target, simulation = comparison["weighted_nhts"], comparison["simulation"]

    figure, axes = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)
    figure.suptitle("NHTS Weekly Mobility Validation", fontsize=20)
    blue, orange = "#1f77b4", "#ff7f0e"

    def paired_bars(axis, labels: list[str], first: list[float], second: list[float], title: str, *, rotate: bool = False) -> None:
        positions = list(range(len(labels)))
        axis.bar([value - 0.18 for value in positions], first, width=0.36, color=blue, label="Weighted NHTS")
        axis.bar([value + 0.18 for value in positions], second, width=0.36, color=orange, label="Weekly simulation")
        axis.set_xticks(positions, labels, rotation=35 if rotate else 0, ha="right" if rotate else "center")
        axis.set_ylabel("Probability")
        axis.set_title(title)

    paired_bars(
        axes[0, 0], categories,
        [target["destination"][category] for category in categories],
        [simulation["destination"][category] for category in categories],
        "Activity destination shares", rotate=True,
    )
    axes[0, 0].legend()
    paired_bars(
        axes[0, 1], bins,
        [target["trip_counts"][trip_bin] for trip_bin in bins],
        [simulation["trip_counts"][trip_bin] for trip_bin in bins],
        "Daily trip-count distribution",
    )
    axes[0, 1].set_xlabel("Trips per person-day")

    chain_labels = comparison["top_chains"]
    positions = list(range(len(chain_labels)))
    axes[1, 0].barh([value - 0.18 for value in positions], [target["chains"].get(chain, 0) for chain in chain_labels], height=0.36, color=blue, label="Weighted NHTS")
    axes[1, 0].barh([value + 0.18 for value in positions], [simulation["chains"].get(chain, 0) for chain in chain_labels], height=0.36, color=orange, label="Weekly simulation")
    axes[1, 0].set_yticks(positions, chain_labels)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("Probability")
    axes[1, 0].set_title("Most common complete chains")

    residual = [[comparison["od_residual"][f"{origin}|{destination}"] for destination in categories] for origin in categories]
    maximum = max(abs(value) for row in residual for value in row) or 1.0
    image_plot = axes[1, 1].imshow(residual, cmap="RdBu_r", vmin=-maximum, vmax=maximum)
    axes[1, 1].set_xticks(range(len(categories)), categories, rotation=35, ha="right")
    axes[1, 1].set_yticks(range(len(categories)), categories)
    axes[1, 1].set_title("OD residual: simulation − NHTS")
    colorbar = figure.colorbar(image_plot, ax=axes[1, 1])
    colorbar.set_label("Probability-point difference")

    figure.savefig(image, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return image
