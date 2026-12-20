"""Placement maps for Vaxim generated artifacts."""
from __future__ import annotations
import csv
import html
import json
from pathlib import Path
from .basemaps import focus_leaflet_study_area, local_leaflet_basemap
from typing import Iterable
from vaxim.visualization.placement_plots import generate_pareto_frontier_plot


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
    solutions: dict[str, dict[str, object]] = {}
    for solution_rows in grouped.values():
        common = solution_rows[0]
        try:
            radius_m = float(common.get("radius_km") or 0) * 1000
        except (KeyError, ValueError):
            continue
        solution_key = common.get("profile_id") or common.get("budget")
        if not solution_key:
            continue
        sites = [
            {"lat": float(row["latitude"]), "lon": float(row["longitude"]), "id": row.get("site_name") or row.get("site_id") or "Parking location"}
            for row in solution_rows
            if row.get("row_type") in {"mobile_van", "routine_van", "mua_van"} and row.get("latitude") and row.get("longitude")
        ]
        label = solution_key if common.get("profile_id") else f"k={solution_key}"
        solutions[solution_key] = {"sites": sites, "radius": radius_m, "selected": int(common.get("mobile_van_count") or len(sites)), "label": label}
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
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mobile-van placement frontier</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#controls{{height:58px;padding:8px 16px;box-sizing:border-box;background:#fff;position:relative;z-index:2}}#map{{height:calc(100vh - 58px)}}.van-pin{{background:transparent;border:0}}.legend{{background:#fff;padding:8px}}</style></head><body><div id="controls"><b>Plan: <span id="value"></span></b><input id="slider" type="range" min="0" max="{len(solutions)-1}" value="0" step="1" style="width:280px"><span id="detail"></span></div><div id="map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>const data={payload},ks=Object.keys(data.solutions),map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{{radius:4,color:'#18794e',fillOpacity:.8}}).addTo(map).bindPopup('Existing healthcare'));const vans=L.layerGroup().addTo(map),s=document.getElementById('slider'),v=document.getElementById('value'),d=document.getElementById('detail');function pinIcon(){{const svg='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({{className:'van-pin',html:svg,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]}})}}function draw(){{const z=data.solutions[ks[s.value]];v.textContent=z.label;d.textContent=' — '+z.selected+' selected, radius '+(z.radius/1000).toFixed(3)+' km';vans.clearLayers();z.sites.forEach(x=>{{L.marker([x.lat,x.lon],{{icon:pinIcon()}}).addTo(vans).bindPopup('Mobile vaccination van: '+x.id);L.circle([x.lat,x.lon],{{radius:z.radius,color:'#175cd3',fillColor:'#175cd3',fillOpacity:.08,weight:1}}).addTo(vans)}})}}s.oninput=draw;draw();const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const box=L.DomUtil.create('div','legend');box.innerHTML='Green: existing healthcare<br>Blue pin/circle: mobile van and optimized radius';return box}};legend.addTo(map);</script></body></html>''', encoding="utf-8")
    return output

def _write_epsilon_triangle_map_html(output: Path, payload: str, center: tuple[float, float]) -> Path:
    """Write the interactive ε-priority map and its floating triangle control."""

    document = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ε-constraint placement triangle</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}*{box-sizing:border-box}body{margin:0}#map{height:100vh}.van-pin{background:transparent;border:0}.legend,.prioritization{background:#0a1725e8;color:#e9f2ff;padding:8px;border:1px solid #ffffff20;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px);border-radius:10px}.prioritization{width:250px}.prioritization h2{margin:0 0 4px;font-size:15px}.priority-legend{border-top:1px solid #ffffff20;margin-top:7px;padding-top:6px}.legend-row{display:flex;align-items:center;gap:6px;line-height:20px;font-size:12px;color:#cbd9e7}.legend-icon{display:inline-flex;width:18px;height:18px;align-items:center;justify-content:center;flex:0 0 18px}.legend-dot{width:9px;height:9px;border-radius:50%;background:#18794e}.legend-square{width:12px;height:12px;background:rgba(182,95,207,.16);border:1px solid rgb(122,62,157)}.legend-pin{width:14px;height:16px}.legend-line{width:17px;border-top:3px solid #000}.prioritization svg{display:block;width:100%;touch-action:none;user-select:none}.prioritization .frame{display:none}.prioritization .point{fill:#000;stroke:none;pointer-events:none}.prioritization .selector{fill:#fff;stroke:#000;stroke-width:3;pointer-events:none}.prioritization text{font-size:12px;fill:#e9f2ff;font-weight:600}</style></head><body><div id="map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);const muaLayer=L.geoJSON(null,{style:{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}).addTo(map);if(data.boundary){const county={type:'Feature',properties:{},geometry:data.boundary};data.mua.features.forEach(feature=>{try{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}catch(error){console.warn('Unable to clip MUA feature',error)}});L.geoJSON(data.boundary,{style:{color:'#000',weight:3,fillOpacity:0}}).addTo(map)}else if(data.mua.features&&data.mua.features.length)muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{radius:4,color:'#18794e',fillOpacity:.8}).addTo(map).bindPopup('Existing healthcare'));const vans=L.layerGroup().addTo(map),detail=L.control({position:'topleft'});detail.onAdd=()=>{const box=L.DomUtil.create('div','legend');box.id='detail';box.setAttribute('aria-live','polite');return box};detail.addTo(map);const priority=L.control({position:'bottomleft'});priority.onAdd=()=>{const box=L.DomUtil.create('div','prioritization');box.innerHTML='<h2>Prioritization</h2><svg id="triangle" viewBox="0 0 300 270" role="application" aria-label="Policy priority triangle. Drag the white selector to choose the nearest plan."><defs><radialGradient id="coverage-red" gradientUnits="userSpaceOnUse" cx="150" cy="25" r="285"><stop offset="0" stop-color="#f12e22"/><stop offset="1" stop-color="#f12e22" stop-opacity="0"/></radialGradient><radialGradient id="resources-green" gradientUnits="userSpaceOnUse" cx="270" cy="225" r="285"><stop offset="0" stop-color="#4fbe41"/><stop offset="1" stop-color="#4fbe41" stop-opacity="0"/></radialGradient></defs><polygon points="150,25 30,225 270,225" fill="#2931d9"/><polygon points="150,25 30,225 270,225" fill="url(#coverage-red)"/><polygon points="150,25 30,225 270,225" fill="url(#resources-green)"/><path class="frame" d="M150 25 L30 225 L270 225 Z"/><g id="plan-points"></g><circle id="selector" class="selector" r="9"/><text x="150" y="17" text-anchor="middle">Coverage</text><text x="20" y="247">Desert</text><text x="236" y="247">Resources</text></svg><div class="priority-legend" aria-label="Map legend"><div class="legend-row"><span class="legend-icon"><span class="legend-dot"></span></span>Existing healthcare</div><div class="legend-row"><span class="legend-icon"><svg class="legend-pin" viewBox="0 0 24 34" aria-hidden="true"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#a855f7" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg></span>Mobile van</div><div class="legend-row"><span class="legend-icon"><span class="legend-square"></span></span>HRSA MUA/P</div><div class="legend-row"><span class="legend-icon"><span class="legend-line"></span></span>County boundary</div></div>';L.DomEvent.disableClickPropagation(box);L.DomEvent.disableScrollPropagation(box);return box};priority.addTo(map);const svg=document.getElementById('triangle'),pointLayer=document.getElementById('plan-points'),selector=document.getElementById('selector'),detailBox=document.getElementById('detail');let selected=null;const xy=p=>[150*p.coverage+30*p.desert+270*p.resources,25*p.coverage+225*p.desert+225*p.resources];const bounded=(x,y)=>{y=Math.max(25,Math.min(225,y));const fraction=(y-25)/200,left=150-120*fraction,right=150+120*fraction;return[Math.max(left,Math.min(right,x)),y]};function choose(profile){selected=profile;vans.clearLayers();detailBox.textContent='Plan ID: '+profile.id;if(profile.status==='INFEASIBLE')return;profile.sites.forEach(site=>{L.marker([site.lat,site.lon],{icon:pinIcon()}).addTo(vans).bindPopup('Mobile vaccination van: '+site.id);L.circle([site.lat,site.lon],{radius:profile.radius,color:'#175cd3',fillColor:'#175cd3',fillOpacity:.08,weight:1}).addTo(vans)})}function pinIcon(){const icon='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#a855f7" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({className:'van-pin',html:icon,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]})}function moveSelector(event){const rect=svg.getBoundingClientRect(),[x,y]=bounded((event.clientX-rect.left)*300/rect.width,(event.clientY-rect.top)*270/rect.height);selector.setAttribute('cx',x);selector.setAttribute('cy',y);let nearest=data.profiles[0],best=Infinity;data.profiles.forEach(profile=>{const [px,py]=xy(profile),distance=(px-x)**2+(py-y)**2;if(distance<best){best=distance;nearest=profile}});if(nearest!==selected)choose(nearest)}data.profiles.forEach(profile=>{const [x,y]=xy(profile),dot=document.createElementNS('http://www.w3.org/2000/svg','circle');dot.setAttribute('cx',x);dot.setAttribute('cy',y);dot.setAttribute('r',6);dot.setAttribute('class','point');pointLayer.appendChild(dot)});svg.addEventListener('pointerdown',event=>{svg.setPointerCapture(event.pointerId);moveSelector(event)});svg.addEventListener('pointermove',event=>{if(svg.hasPointerCapture(event.pointerId))moveSelector(event)});svg.addEventListener('pointerup',event=>svg.releasePointerCapture(event.pointerId));const initial=xy(data.profiles[0]);selector.setAttribute('cx',initial[0]);selector.setAttribute('cy',initial[1]);choose(data.profiles[0]);</script></body></html>'''
    # SVG radial gradients alpha-composite and mute the mixed colors.  A tiny
    # canvas instead applies the three policy weights directly to RGB values.
    triangle_markup = '<defs><radialGradient id="coverage-red" gradientUnits="userSpaceOnUse" cx="150" cy="25" r="285"><stop offset="0" stop-color="#f12e22"/><stop offset="1" stop-color="#f12e22" stop-opacity="0"/></radialGradient><radialGradient id="resources-green" gradientUnits="userSpaceOnUse" cx="270" cy="225" r="285"><stop offset="0" stop-color="#4fbe41"/><stop offset="1" stop-color="#4fbe41" stop-opacity="0"/></radialGradient></defs><polygon points="150,25 30,225 270,225" fill="#2931d9"/><polygon points="150,25 30,225 270,225" fill="url(#coverage-red)"/><polygon points="150,25 30,225 270,225" fill="url(#resources-green)"/>'
    direct_color_canvas = '<foreignObject x="0" y="0" width="300" height="270" pointer-events="none"><canvas id="triangle-colors" width="300" height="270" style="width:300px;height:270px"></canvas></foreignObject>'
    document = document.replace(triangle_markup, direct_color_canvas).replace(
        "const svg=document.getElementById('triangle'),pointLayer=document.getElementById('plan-points'),selector=document.getElementById('selector'),detailBox=document.getElementById('detail');let selected=null;",
        "const svg=document.getElementById('triangle'),colorCanvas=document.getElementById('triangle-colors'),pointLayer=document.getElementById('plan-points'),selector=document.getElementById('selector'),detailBox=document.getElementById('detail');function drawTriangleColors(){const context=colorCanvas.getContext('2d'),image=context.createImageData(300,270),red=[241,46,34],green=[79,190,65],blue=[41,49,217];for(let y=25;y<=225;y++){const coverage=(225-y)/200,left=150-120*(1-coverage),right=150+120*(1-coverage);for(let x=Math.ceil(left);x<=Math.floor(right);x++){const resources=(x-left)/(right-left)*(1-coverage),desert=1-coverage-resources,index=(y*300+x)*4;[0,1,2].forEach(channel=>image.data[index+channel]=Math.round(red[channel]*coverage+green[channel]*resources+blue[channel]*desert));image.data[index+3]=255}}context.putImageData(image,0,0)}drawTriangleColors();let selected=null;",
    )
    document = document.replace(
        "{icon:pinIcon()}).addTo(vans).bindPopup('Mobile vaccination van: '+site.id)",
        "{icon:pinIcon(site.location_id)}).addTo(vans).bindPopup('Location '+site.location_id)",
    ).replace(
        "function pinIcon(){const icon='<svg width=\"30\" height=\"42\" viewBox=\"0 0 24 34\" xmlns=\"http://www.w3.org/2000/svg\"><path d=\"M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z\" fill=\"#a855f7\" stroke=\"#fff\" stroke-width=\"1.4\"/><circle cx=\"12\" cy=\"12\" r=\"4.2\" fill=\"#fff\"/></svg>';",
        "function pinIcon(number){const icon='<svg width=\"30\" height=\"42\" viewBox=\"0 0 24 34\" xmlns=\"http://www.w3.org/2000/svg\"><path d=\"M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z\" fill=\"#a855f7\" stroke=\"#fff\" stroke-width=\"1.4\"/><circle cx=\"12\" cy=\"12\" r=\"6\" fill=\"#fff\"/><text x=\"12\" y=\"15\" text-anchor=\"middle\" font-family=\"system-ui\" font-size=\"7\" font-weight=\"700\" fill=\"#111\">'+number+'</text></svg>';",
    )
    output.write_text(document.replace("__PAYLOAD__", payload).replace("__LAT__", f"{center[0]:.6f}").replace("__LON__", f"{center[1]:.6f}"), encoding="utf-8")
    themed_document = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ABM uptake flows</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}*{box-sizing:border-box}body{margin:0}#map{height:100vh}.van-pin{background:transparent;border:0}#uptake-controls{position:fixed;z-index:1000;left:16px;top:16px;width:340px;padding:12px;border:1px solid #ffffff20;border-radius:10px;background:#0a1725e8;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px)}.panel-title{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:13px;font-weight:650}.seed-row{display:flex;align-items:center;gap:6px;margin-top:10px;color:#cbd9e7;font-size:12px;font-weight:600}.seed-row select{border:1px solid #ffffff20;border-radius:6px;background:#a855f7;color:#e9f2ff;padding:6px 9px;font:inherit;cursor:pointer}.legend-row{margin-top:10px;padding-top:8px;border-top:1px solid #ffffff20;color:#cbd9e7;font-size:12px;line-height:1.5}.legend-line{display:inline-block;width:17px;border-top:3px solid #175cd3;vertical-align:middle;margin-right:6px}.legend-pin{display:inline-block;width:12px;height:16px;vertical-align:middle;margin-right:6px}</style></head><body><div id="map" aria-label="Synthetic ABM home-to-site uptake flows"></div><section id="uptake-controls" aria-label="ABM uptake flow controls"><div class="panel-title"><span>Simulated uptake flows</span><strong id="flow-count"></strong></div><div class="seed-row"><label for="seed">Simulation run</label><select id="seed"><option value="all">All runs</option></select></div><div class="legend-row"><span class="legend-line"></span>Straight-line home-to-site trips<br><span class="legend-pin"><svg viewBox="0 0 24 34" aria-hidden="true"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg></span>Mobile vaccination sites</div></section><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);const select=document.getElementById('seed'),count=document.getElementById('flow-count'),seeds=[...new Set(data.flows.map(flow=>flow[4]))].sort((a,b)=>a-b);seeds.forEach(seed=>{const option=document.createElement('option');option.value=seed;option.textContent='Run '+seed;select.appendChild(option)});const FlowLayer=L.Layer.extend({onAdd(map){this.map=map;this.canvas=L.DomUtil.create('canvas','leaflet-zoom-animated');map.getPanes().overlayPane.appendChild(this.canvas);map.on('moveend zoomend resize',this.redraw,this);this.redraw()},onRemove(map){map.getPanes().overlayPane.removeChild(this.canvas);map.off('moveend zoomend resize',this.redraw,this)},redraw(){const size=this.map.getSize(),top=this.map.containerPointToLayerPoint([0,0]);this.canvas.width=size.x;this.canvas.height=size.y;L.DomUtil.setPosition(this.canvas,top);const ctx=this.canvas.getContext('2d'),wanted=select.value;ctx.clearRect(0,0,size.x,size.y);ctx.strokeStyle='rgba(23,92,211,.045)';ctx.lineWidth=1;ctx.beginPath();let visible=0;for(const flow of data.flows){if(wanted!=='all'&&String(flow[4])!==wanted)continue;const home=this.map.latLngToContainerPoint([flow[0],flow[1]]),site=this.map.latLngToContainerPoint([flow[2],flow[3]]);ctx.moveTo(home.x,home.y);ctx.lineTo(site.x,site.y);visible++}ctx.stroke();count.textContent=wanted==='all'?'All runs':'Run '+wanted}});const layer=new FlowLayer().addTo(map);select.onchange=()=>layer.redraw();function pinIcon(){const svg='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({className:'van-pin',html:svg,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]})}data.outlets.forEach(site=>L.marker([site.lat,site.lon],{icon:pinIcon()}).addTo(map).bindPopup('Mobile vaccination site: '+site.label));</script></body></html>'''
    return output

def generate_epsilon_triangle_map(
    frontier_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    output_path: str | Path | None = None,
    mua_geojson: str | Path | None = None,
    county_boundary_json: str | Path | None = None,
) -> Path:
    """Write a map controlled by a snapping coverage/desert/resources triangle.

    The frontier must be produced by the fixed ε-constraint triangle optimizer.
    Dragging or clicking in the triangle snaps to one of its recorded profiles.
    """

    frontier, healthcare = Path(frontier_csv), Path(healthcare_csv)
    if not frontier.is_file() or not healthcare.is_file():
        raise FileNotFoundError("Both the epsilon frontier CSV and healthcare CSV are required")
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    with healthcare.open(newline="", encoding="utf-8-sig") as handle:
        health = [row for row in csv.DictReader(handle) if row.get("latitude") and row.get("longitude")]
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        profile_id = row.get("profile_id")
        if profile_id:
            grouped.setdefault(profile_id, []).append(row)
    profiles: list[dict[str, object]] = []
    for profile_id, profile_rows in sorted(grouped.items()):
        common = profile_rows[0]
        try:
            coverage, desert, resources = (float(common[key]) for key in ("coverage_weight", "desert_weight", "resource_weight"))
        except (KeyError, TypeError, ValueError):
            continue
        sites = [
            {"lat": float(row["latitude"]), "lon": float(row["longitude"]), "source_id": row.get("site_id") or ""}
            for row in profile_rows
            if row.get("row_type") in {"mobile_van", "routine_van", "mua_van"} and row.get("latitude") and row.get("longitude")
        ]
        sites.sort(key=lambda site: str(site["source_id"]))
        for location_id, site in enumerate(sites, start=1):
            site["location_id"] = location_id
        try:
            radius_m = float(common.get("radius_km") or 0) * 1000
        except ValueError:
            radius_m = 0
        profiles.append({
            "id": profile_id, "coverage": coverage, "desert": desert, "resources": resources,
            "sites": sites, "radius": radius_m, "selected": int(common.get("mobile_van_count") or len(sites)),
            "covered": common.get("covered_clients") or "0", "total": common.get("total_clients") or "0",
            "desertCovered": common.get("desert_covered_clients") or "0", "desertTotal": common.get("desert_total_clients") or "0",
            "status": common.get("solver_status") or "UNKNOWN", "reason": common.get("infeasibility_reason") or "",
        })
    if not profiles:
        raise ValueError("The frontier CSV has no epsilon triangle profiles")
    points = [{"lat": float(row["latitude"]), "lon": float(row["longitude"])} for row in health]
    for profile in profiles:
        points.extend(profile["sites"])
    if not points:
        raise ValueError("The epsilon frontier and healthcare inventory contain no mappable coordinates")
    center = (sum(point["lat"] for point in points) / len(points), sum(point["lon"] for point in points) / len(points))
    mua_data: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson is not None:
        mua_path = Path(mua_geojson)
        if not mua_path.is_file():
            raise FileNotFoundError(f"MUA GeoJSON was not found: {mua_path}")
        with mua_path.open(encoding="utf-8") as handle:
            mua_data = json.load(handle)
    boundary: object | None = None
    if county_boundary_json is not None:
        boundary_path = Path(county_boundary_json)
        if not boundary_path.is_file():
            raise FileNotFoundError(f"County boundary JSON was not found: {boundary_path}")
        records = json.loads(boundary_path.read_text(encoding="utf-8"))
        if isinstance(records, list) and records and isinstance(records[0], dict):
            boundary = records[0].get("geojson")
    payload = json.dumps({"profiles": profiles, "health": health, "mua": mua_data, "boundary": boundary}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else frontier.with_name(f"{frontier.stem}_triangle_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_epsilon_triangle_map_html(output, payload, center)
    roads = healthcare.with_name(healthcare.name.replace("_healthcare_locations.csv", "_road_edges.csv"))
    output.write_text(focus_leaflet_study_area(local_leaflet_basemap(output.read_text(encoding="utf-8"), roads if roads != healthcare else None)), encoding="utf-8")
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
