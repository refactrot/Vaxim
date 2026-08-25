"""Publication-quality diagnostics for completed Vaxim mobility assignments."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vaxim.mobility.weekly_validation import validate_weekly_assignment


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
