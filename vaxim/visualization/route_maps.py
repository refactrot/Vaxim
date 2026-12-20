"""Route maps for Vaxim generated artifacts."""
from __future__ import annotations
import csv
import json
import re
from pathlib import Path
from typing import Mapping
from vaxim.progress import report_progress
from vaxim.routing import NoPathError, load_road_graph
from .basemaps import focus_leaflet_study_area, local_leaflet_basemap


def generate_vaccination_route_map(
    schedule_json: str | Path,
    road_edges_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    mua_geojson: str | Path | None = None,
    county_boundary_json: str | Path | None = None,
    output_path: str | Path | None = None,
    location_ids: Mapping[str, int] | None = None,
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
    if location_ids is None:
        raw_site_ids = {
            str(stop.get("stop_id", "")).removeprefix("stop:").split("#", 1)[0]
            for trip in trips if isinstance(trip, dict)
            for stop in (trip.get("stops") or []) if isinstance(stop, dict)
        }
        location_ids = {site_id: index for index, site_id in enumerate(sorted(raw_site_ids), start=1)}
    with healthcare_path.open(newline="", encoding="utf-8-sig") as handle:
        healthcare = [row for row in csv.DictReader(handle) if row.get("latitude") and row.get("longitude")]
    depots: dict[str, tuple[float, float]] = {}
    for row in healthcare:
        source_id = (row.get("source_id") or "").strip()
        if source_id:
            depots[f"depot:{source_id}"] = (float(row["latitude"]), float(row["longitude"]))
    ordered_trips = sorted(
        trips,
        key=lambda item: (
            str(item.get("date", "")),
            str(item.get("van_id", "")),
            int(item.get("trip_number", 0)),
        ),
    )
    def show_route_progress(completed: int) -> None:
        """Report to the workspace UI, or retain the CLI's in-place bar."""

        total = len(ordered_trips)
        if report_progress("Routes", completed, total):
            return
        filled = round(24 * completed / total) if total else 24
        print(
            f"    Routes: [{'#' * filled}{'-' * (24 - filled)}] {completed}/{total}",
            end="\r",
            flush=True,
        )

    show_route_progress(0)
    graph = load_road_graph(edge_path)
    routes: dict[str, dict[str, object]] = {}
    day_dates = sorted({str(trip.get("date", "")) for trip in trips if isinstance(trip, dict)})
    day_indices = {date: index for index, date in enumerate(day_dates)}
    day_clocks: dict[tuple[str, str], float] = {}
    all_points: list[dict[str, float]] = []
    for trip_index, raw_trip in enumerate(ordered_trips, 1):
        if not isinstance(raw_trip, dict):
            raise ValueError("schedule JSON trips must be objects")
        van_id, depot_id = str(raw_trip.get("van_id", "")), str(raw_trip.get("depot_id", ""))
        if not van_id or depot_id not in depots:
            raise ValueError(f"Trip has no usable van/depot reference: {raw_trip!r}")
        date = str(raw_trip.get("date", ""))
        stops = raw_trip.get("stops")
        if not isinstance(stops, list) or not stops:
            show_route_progress(trip_index)
            continue
        route = routes.setdefault(
            van_id,
            {"van_id": van_id, "segments": [], "stops": [], "trips": [], "animation": [], "last_depot_id": None},
        )
        visit_stops: list[dict[str, object]] = []
        for stop in stops:
            if not isinstance(stop, dict):
                raise ValueError(f"Trip for {van_id} contains an invalid stop")
            try:
                source_id = str(stop["stop_id"]).removeprefix("stop:").split("#", 1)[0]
                location_id = location_ids.get(source_id)
                if location_id is None:
                    raise ValueError(f"Stop {source_id!r} has no selected-candidate location ID")
                visit_stops.append({
                    "id": f"Location {location_id}", "location_id": location_id,
                    "lat": float(stop["latitude"]), "lon": float(stop["longitude"]),
                    "doses": int(stop.get("doses_delivered", 0)), "service_minutes": int(stop.get("service_minutes", 0)),
                })
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Trip for {van_id} contains an invalid stop") from exc
        # A van may refill at a different depot before its next trip.  Include
        # that repositioning leg so the displayed route is continuous in the
        # same order as the van's schedule.
        previous_depot_id = route["last_depot_id"]
        reposition_path: list[list[float]] | None = None
        reposition_meters = 0.0
        if isinstance(previous_depot_id, str) and previous_depot_id != depot_id:
            origin, destination = depots[previous_depot_id], depots[depot_id]
            try:
                node_ids, reposition_meters = graph.shortest_path(origin, destination)
            except NoPathError as exc:
                raise NoPathError(
                    f"{van_id} has no directed A* repositioning path from {origin} to {destination}"
                ) from exc
            reposition_path = [[graph.nodes[node_id][0], graph.nodes[node_id][1]] for node_id in node_ids]
            route["segments"].append(reposition_path)

        points = [depots[depot_id], *((stop["lat"], stop["lon"]) for stop in visit_stops), depots[depot_id]]
        trip_paths: list[tuple[list[list[float]], float]] = []
        for origin, destination in zip(points, points[1:]):
            try:
                node_ids, meters = graph.shortest_path(origin, destination)
            except NoPathError as exc:
                raise NoPathError(f"{van_id} has no directed A* path from {origin} to {destination}") from exc
            path = [[graph.nodes[node_id][0], graph.nodes[node_id][1]] for node_id in node_ids]
            route["segments"].append(path)
            trip_paths.append((path, meters))
        route["stops"].append({
            "id": depot_id, "lat": depots[depot_id][0], "lon": depots[depot_id][1],
            "number": 0, "kind": "depot_start", "day": day_indices[date],
        })
        for stop in visit_stops:
            route["stops"].append({**stop, "number": stop["location_id"], "day": day_indices[date]})
            all_points.append({"lat": stop["lat"], "lon": stop["lon"]})

        clock_key = (van_id, date)
        first_trip_of_day = clock_key not in day_clocks
        clock = day_clocks.setdefault(clock_key, 8 * 60.0)
        if first_trip_of_day:
            parked_depot_id = previous_depot_id if isinstance(previous_depot_id, str) else depot_id
            parked_stop = next(
                (stop for stop in reversed(route["stops"]) if stop["id"] == parked_depot_id),
                route["stops"][0],
            )
            route["animation"].append({
                "day": day_indices[date], "start": 0, "end": clock,
                "kind": "dwell", "lat": parked_stop["lat"], "lon": parked_stop["lon"],
                "number": parked_stop["number"], "stop_id": parked_depot_id, "at_depot": True,
            })
        total_meters = sum(meters for _path, meters in trip_paths)
        travel_minutes = float(raw_trip.get("travel_minutes", 0))
        if reposition_path is not None:
            reposition_minutes = max(
                1.0,
                travel_minutes * reposition_meters / max(total_meters, 1.0),
            )
            route["animation"].append({
                "day": day_indices[date], "start": clock,
                "end": clock + reposition_minutes, "kind": "reposition",
                "path": reposition_path,
            })
            clock += reposition_minutes
        for leg_index, (path, meters) in enumerate(trip_paths):
            duration = travel_minutes * (meters / total_meters) if total_meters else travel_minutes / len(trip_paths)
            route["animation"].append({
                "day": day_indices[date], "start": clock, "end": clock + duration,
                "kind": "travel", "path": path,
            })
            clock += duration
            if leg_index < len(visit_stops):
                stop = visit_stops[leg_index]
                dwell = float(stop["service_minutes"])
                route["animation"].append({
                    "day": day_indices[date], "start": clock, "end": clock + dwell,
                    "kind": "dwell", "lat": stop["lat"], "lon": stop["lon"],
                    "number": stop["location_id"], "stop_id": stop["id"],
                })
                clock += dwell
        day_clocks[clock_key] = clock
        route["trips"].append({
            "date": str(raw_trip.get("date", "")), "trip_number": int(raw_trip.get("trip_number", 0)),
            "depot_id": depot_id, "depot_lat": depots[depot_id][0], "depot_lon": depots[depot_id][1],
            "stops": visit_stops,
            "travel_minutes": int(raw_trip.get("travel_minutes", 0)), "service_minutes": int(raw_trip.get("service_minutes", 0)),
        })
        route["stops"].append({
            "id": depot_id, "lat": depots[depot_id][0], "lon": depots[depot_id][1],
            "number": 0, "kind": "depot_return", "day": day_indices[date],
        })
        route["last_depot_id"] = depot_id
        all_points.append({"lat": depots[depot_id][0], "lon": depots[depot_id][1]})
        show_route_progress(trip_index)
    if not routes:
        raise ValueError("schedule JSON has no trips with stops")
    # Fill each midnight-to-midnight day so every van remains visible and
    # parked at a depot outside its scheduled travel and service windows.
    for route in routes.values():
        route_stops = route["stops"]
        assert isinstance(route_stops, list)
        animation = route["animation"]
        assert isinstance(animation, list)
        for day_index in range(len(day_dates)):
            day_events = [event for event in animation if event["day"] == day_index]
            if not day_events:
                prior_stops = [
                    stop for stop in route_stops if int(stop["day"]) <= day_index
                ]
                home_stop = prior_stops[-1] if prior_stops else route_stops[0]
                animation.append({
                    "day": day_index, "start": 0, "end": 1440, "kind": "dwell",
                    "lat": home_stop["lat"], "lon": home_stop["lon"],
                    "number": home_stop["number"], "stop_id": home_stop["id"], "at_depot": True,
                })
                continue
            last_event = max(day_events, key=lambda event: event["end"])
            if last_event["kind"] == "dwell":
                parked = last_event
            else:
                latitude, longitude = last_event["path"][-1]
                day_stops = [
                    stop for stop in route_stops if int(stop["day"]) == day_index
                ]
                parked = min(
                    day_stops,
                    # A depot may appear more than once in a route.  On an
                    # exact coordinate tie, retain its latest visit number so
                    # the animated stop labels never move backward.
                    key=lambda stop: (
                        (float(stop["lat"]) - latitude) ** 2
                        + (float(stop["lon"]) - longitude) ** 2,
                        -int(stop["number"]),
                    ),
                )
            if last_event["end"] < 1440:
                animation.append({
                    "day": day_index, "start": last_event["end"], "end": 1440,
                    "kind": "dwell", "lat": parked["lat"], "lon": parked["lon"],
                    "number": parked["number"], "stop_id": parked["id"], "at_depot": True,
                })
    mua_data: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson and Path(mua_geojson).is_file():
        mua_data = json.loads(Path(mua_geojson).read_text(encoding="utf-8"))
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records and isinstance(records[0], dict):
            boundary = records[0].get("geojson")
    center = (sum(point["lat"] for point in all_points) / len(all_points), sum(point["lon"] for point in all_points) / len(all_points))
    payload = json.dumps({"routes": list(routes.values()), "dates": day_dates, "health": healthcare, "mua": mua_data, "boundary": boundary}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else schedule_path.with_name("vaccination_route_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    """
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Vaccination van routes</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#map{{height:100vh}}.van-pin{{background:transparent;border:0}}.legend{{background:#fff;padding:8px;line-height:1.35}.schedule-popup{{max-height:280px;overflow:auto;min-width:260px}}.schedule-popup ol{{padding-left:22px;margin:4px 0}}</style></head><body><div id="map" aria-label="Vaccination van routes map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data={payload},map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);const esc=x=>String(x).replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));const color=i=>`hsl(${{(i*137.508)%360}},72%,42%)`;const muaLayer=L.geoJSON(null,{{style:{{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}}}).addTo(map);if(data.boundary){{const county={{type:'Feature',properties:{{}},geometry:data.boundary}};data.mua.features.forEach(feature=>{{try{{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}}catch(error){{console.warn('Unable to clip MUA feature',error)}}}});L.geoJSON(data.boundary,{{style:{{color:'#000',weight:3,fillOpacity:0}}}}).addTo(map)}}else muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{{radius:3,color:'#18794e',fillOpacity:.75}}).addTo(map).bindPopup('Healthcare/depot: '+esc(x.name||x.source_id)));function pin(number,tint){{const svg=`<svg width="32" height="44" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${{tint}}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6.2" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700" fill="#111">${{number}}</text></svg>`;return L.divIcon({{className:'van-pin',html:svg,iconSize:[32,44],iconAnchor:[16,44],popupAnchor:[0,-38]}})}}function popup(route){{let body=`<div class="schedule-popup"><b>${{esc(route.van_id)}}</b>`;route.trips.forEach(trip=>{{body+=`<hr><b>${{esc(trip.date)}} · Trip ${{trip.trip_number}}</b><br>Depot: ${{esc(trip.depot_id)}}<br>${{trip.travel_minutes}} travel min · ${{trip.service_minutes}} service min<ol>`;trip.stops.forEach(stop=>{{body+=`<li>${{esc(stop.id)}} — ${{stop.doses}} doses</li>`}});body+='</ol>'}});return body+'</div>'}}data.routes.forEach((route,index)=>{{const tint=color(index),line=L.polyline(route.segments,{{color:tint,weight:5,opacity:.82}}).addTo(map).bindPopup(popup(route));line.on('click',()=>line.openPopup());route.stops.forEach(stop=>L.marker([stop.lat,stop.lon],{{icon:pin(stop.number,tint)}}).addTo(map).bindPopup(`<b>${{esc(route.van_id)}} · Stop ${{stop.number}}</b><br>${{esc(stop.id)}}<br>${{stop.doses}} doses`))}});const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const box=L.DomUtil.create('div','legend');box.innerHTML='<b>Vaccination routes</b><br>Colored line/pin: van route and ordered stop<br>Green: Existing healthcare/depot<br>Purple: MUA/P<br>Black: county boundary<br>Click a route for its full schedule';return box}};legend.addTo(map);</script></body></html>''',encoding="utf-8")
    """
    document = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Vaccination van routes</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{margin:0;font-family:system-ui}#map{height:100vh}.van-pin{background:transparent;border:0}.legend{background:#fff;padding:8px;line-height:1.35}.schedule-popup{max-height:280px;overflow:auto;min-width:260px}.schedule-popup ol{padding-left:22px;margin:4px 0}</style></head><body><div id="map" aria-label="Vaccination van routes map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const color=i=>`hsl(${(i*137.508)%360},72%,42%)`;const muaLayer=L.geoJSON(null,{style:{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}).addTo(map);if(data.boundary){const county={type:'Feature',properties:{},geometry:data.boundary};data.mua.features.forEach(feature=>{try{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}catch(error){console.warn('Unable to clip MUA feature',error)}});L.geoJSON(data.boundary,{style:{color:'#000',weight:3,fillOpacity:0}}).addTo(map)}else muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{radius:3,color:'#18794e',fillOpacity:.75}).addTo(map).bindPopup('Healthcare/depot: '+esc(x.name||x.source_id)));function pin(number,tint){const svg=`<svg width="32" height="44" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${tint}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6.2" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700" fill="#111">${number}</text></svg>`;return L.divIcon({className:'van-pin',html:svg,iconSize:[32,44],iconAnchor:[16,44],popupAnchor:[0,-38]})}function popup(route){let body=`<div class="schedule-popup"><b>${esc(route.van_id)}</b>`;route.trips.forEach(trip=>{body+=`<hr><b>${esc(trip.date)} · Trip ${trip.trip_number}</b><br>Depot: ${esc(trip.depot_id)}<br>${trip.travel_minutes} travel min · ${trip.service_minutes} service min<ol>`;trip.stops.forEach(stop=>{body+=`<li>${esc(stop.id)} — ${stop.doses} doses</li>`});body+='</ol>'});return body+'</div>'}data.routes.forEach((route,index)=>{const tint=color(index),line=L.polyline(route.segments,{color:tint,weight:5,opacity:.82}).addTo(map).bindPopup(popup(route));line.on('click',()=>line.openPopup());route.stops.forEach(stop=>L.marker([stop.lat,stop.lon],{icon:pin(stop.number,tint)}).addTo(map).bindPopup(`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>${esc(stop.id)}<br>${stop.doses} doses`))});const legend=L.control({position:'bottomleft'});legend.onAdd=()=>{const box=L.DomUtil.create('div','legend');box.innerHTML='<b>Vaccination routes</b><br>Colored line/pin: van route and ordered stop<br>Green: Existing healthcare/depot<br>Purple: MUA/P<br>Black: county boundary<br>Click a route for its full schedule';return box};legend.addTo(map);</script></body></html>'''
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
        "Colored line/pin: van route and ordered stop<br>Green: Existing healthcare/depot",
        "Colored line/pin: van route and ordered stop, including depot starts and returns<br>Green: Existing healthcare/depot",
    )
    document = document.replace(
        "line.on('click',()=>line.openPopup());",
        "routeLines.push(line);routeStops.push(stops);line.on('click',()=>line.openPopup());line.on('mouseover',()=>{routeLines.forEach(other=>other.setStyle({opacity:other===line ? .82 : 0}));routeStops.forEach(other=>{if(other!==stops&&map.hasLayer(other))map.removeLayer(other)})});line.on('mouseout',()=>{routeLines.forEach(other=>other.setStyle({opacity:.82}));routeStops.forEach(other=>{if(!map.hasLayer(other))other.addTo(map)})});",
    )
    document = r'''<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vaccination van routes</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}*{box-sizing:border-box}body{margin:0}#map{height:100vh}.leaflet-popup-content button{margin-top:8px}
.mode-toggle{display:none!important}.mode-toggle::before{content:"";position:absolute;z-index:0;top:6px;bottom:6px;left:6px;width:calc(50% - 6px);border-radius:999px;background:#a855f7;box-shadow:0 1px 5px #0002;transition:transform .24s ease}.mode-toggle.animation::before{transform:translateX(100%)}.mode-toggle button{position:relative;z-index:1;flex:1;border:0;border-radius:999px;padding:10px 15px;background:transparent;color:#e9f2ff;font:600 15px system-ui;cursor:pointer}.mode-toggle button.active{background:transparent;color:#e9f2ff}.legend-row{display:flex;align-items:center;gap:6px;line-height:20px;font-size:12px;color:#cbd9e7}.legend-icon{display:inline-flex;width:18px;height:18px;align-items:center;justify-content:center;flex:0 0 18px}.legend-dot{width:9px;height:9px;border-radius:50%;background:#18794e}.legend-square{width:12px;height:12px;background:rgba(182,95,207,.16);border:1px solid rgb(122,62,157)}.legend-pin{width:14px;height:16px}.legend-line{width:17px;border-top:3px solid #000}
#animation-controls{position:fixed;z-index:1000;left:16px;top:16px;width:340px;padding:12px;border:1px solid #ffffff20;border-radius:10px;background:#0a1725e8;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px);display:none}.timeline-top{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:13px;font-weight:650}.timeline-buttons{display:flex;align-items:center;gap:5px;margin-top:9px}.timeline-buttons button,.timeline-buttons select,#clear-isolation{border:1px solid #ffffff20;border-radius:6px;background:#a855f7;color:#e9f2ff;padding:6px 9px;font:inherit;cursor:pointer}.timeline-buttons button{font-size:16px;line-height:1}#timeline{width:100%;accent-color:#a855f7;margin:10px 0 3px}.time-row{display:flex;justify-content:space-between;color:#a9bed2;font-size:12px}.skip-night{display:block;margin-top:9px;color:#cbd9e7;font-size:12px;font-weight:600}.skip-night input{accent-color:#a855f7}.van-marker{background:transparent;border:0}.depot-badge{position:absolute;left:50%;top:29px;transform:translateX(-50%);white-space:nowrap;border-radius:999px;background:#18334b;color:#e9f2ff;padding:2px 5px;font:600 9px system-ui;box-shadow:0 1px 3px #0005}.stop-marker{background:transparent;border:0}.isolation{margin-top:8px;font-size:12px;color:#cbd9e7}.legend{background:#0a1725e8;color:#e9f2ff;padding:8px;border:1px solid #ffffff20;border-radius:10px;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px);line-height:1.35}
</style></head><body>
<div id="map" aria-label="Vaccination van routes map"></div>
<div class="mode-toggle" role="group" aria-label="Route display"><button id="map-mode" class="active">Map</button><button id="animation-mode">Animation</button></div>
<section id="animation-controls" aria-label="Animation controls"><div class="timeline-top"><span id="date-label"></span><strong id="clock-label"></strong></div><input id="timeline" type="range" min="0" value="480" aria-label="Scrubbable campaign timeline"><div class="time-row"><span id="timeline-start"></span><span id="timeline-end"></span></div><div class="timeline-buttons"><button id="previous-day" title="Previous day">◀ Day</button><button id="play" title="Play animation">▶</button><button id="next-day" title="Next day">Day ▶</button><select id="speed" aria-label="Animation speed"><option value="0.25">¼×</option><option value="1" selected>1×</option><option value="4">4×</option><option value="16">16×</option></select></div><label class="skip-night"><input id="skip-night" type="checkbox"> Skip night (1 hr)</label><div id="isolation" class="isolation" hidden>Showing one van <button id="clear-isolation">Show all</button></div></section>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>
const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10),colors=['#175cd3','#c4320a','#7a3e9d','#087443','#b42318','#026aa2'];
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);
const esc=value=>String(value).replace(/[&<>"']/g,character=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[character]));
const muaLayer=L.geoJSON(null,{style:{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}).addTo(map);if(data.boundary){const county={type:'Feature',properties:{},geometry:data.boundary};data.mua.features.forEach(feature=>{try{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}catch(error){console.warn('Unable to clip MUA feature',error)}});L.geoJSON(data.boundary,{style:{color:'#000',weight:3,fillOpacity:0}}).addTo(map)}else muaLayer.addData(data.mua);data.health.forEach(location=>L.circleMarker([+location.latitude,+location.longitude],{radius:3,color:'#18794e',fillOpacity:.75}).addTo(map).bindPopup('Healthcare/depot: '+esc(location.name||location.source_id)));
const staticRoutes=L.layerGroup().addTo(map),animationVans=L.layerGroup(),animationStops=L.layerGroup();
const routeById=new Map(data.routes.map((route,index)=>[route.van_id,{route,color:colors[index%colors.length]}]));let animationMode=false,playing=false,campaignMinute=480,isolateId=null,lastFrame=null;
const modeToggle=document.querySelector('.mode-toggle'),modeMap=document.querySelector('#map-mode'),modeAnimation=document.querySelector('#animation-mode'),controls=document.querySelector('#animation-controls'),slider=document.querySelector('#timeline'),dateLabel=document.querySelector('#date-label'),clockLabel=document.querySelector('#clock-label'),isolation=document.querySelector('#isolation'),timelineStart=document.querySelector('#timeline-start'),timelineEnd=document.querySelector('#timeline-end'),skipNight=document.querySelector('#skip-night');if(new URLSearchParams(location.search).get('embed')==='workspace')modeToggle.hidden=true;timelineStart.textContent=data.dates[0]||'Start';timelineEnd.textContent=data.dates.at(-1)||'End';
function numberedPin(number,color){return L.divIcon({className:'stop-marker',iconSize:[30,42],iconAnchor:[15,42],html:`<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${color}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700">${number}</text></svg>`})}
function vanIcon(color,atDepot=false){return L.divIcon({className:'van-marker',iconSize:[34,30],iconAnchor:[17,15],popupAnchor:[0,-13],html:`${atDepot?'<span class="depot-badge">At depot</span>':''}<svg width="34" height="30" viewBox="0 0 34 30" xmlns="http://www.w3.org/2000/svg"><rect x="3" y="7" width="23" height="14" rx="3" fill="${color}" stroke="#fff" stroke-width="2"/><path d="M26 11h4l3 4v6h-7z" fill="${color}" stroke="#fff" stroke-width="2"/><circle cx="10" cy="23" r="3" fill="#172b4d"/><circle cx="27" cy="23" r="3" fill="#172b4d"/></svg>`})}
function mapsUrl(trip){const depot=`${trip.depot_lat},${trip.depot_lon}`,waypoints=trip.stops.map(stop=>`${stop.lat},${stop.lon}`).join('|'),params=new URLSearchParams({api:'1',origin:depot,destination:depot,travelmode:'driving'});if(waypoints)params.set('waypoints',waypoints);return `https://www.google.com/maps/dir/?${params}`}
function staticPopup(route){let body=`<b>${esc(route.van_id)}</b><br>${route.trips.length} scheduled trip${route.trips.length===1?'':'s'}<details><summary>Google Maps directions</summary><ol>`;route.trips.forEach(trip=>{body+=`<li><a href="${esc(mapsUrl(trip))}" target="_blank" rel="noopener">${esc(trip.date)} · Trip ${trip.trip_number}</a><br>${trip.travel_minutes} travel min · ${trip.service_minutes} service min</li>`});return body+'</ol></details>'}
const mapRouteLayers=[];data.routes.forEach((route,index)=>{const color=colors[index%colors.length],routeLayer=L.layerGroup().addTo(staticRoutes),line=L.polyline(route.segments,{color,weight:5,opacity:.82}).addTo(routeLayer).bindPopup(staticPopup(route));route.stops.forEach(stop=>L.marker([stop.lat,stop.lon],{icon:numberedPin(stop.number,color)}).addTo(routeLayer).bindPopup(`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>${esc(stop.id)}`));mapRouteLayers.push(routeLayer);line.on('click',()=>line.openPopup());line.on('mouseover',()=>mapRouteLayers.forEach(other=>{if(other!==routeLayer)staticRoutes.removeLayer(other)}));line.on('mouseout',()=>mapRouteLayers.forEach(other=>{if(other!==routeLayer)staticRoutes.addLayer(other)}))});
function locate(path,fraction){if(path.length===1)return path[0];const lengths=[];let total=0;for(let index=1;index<path.length;index++){const dx=path[index][0]-path[index-1][0],dy=path[index][1]-path[index-1][1],length=Math.hypot(dx,dy);lengths.push(length);total+=length}let remaining=fraction*total;for(let index=1;index<path.length;index++){const length=lengths[index-1];if(remaining<=length||index===path.length-1){const share=length?remaining/length:0;return [path[index-1][0]+(path[index][0]-path[index-1][0])*share,path[index-1][1]+(path[index][1]-path[index-1][1])*share]}remaining-=length}return path[path.length-1]}
function separateCoincidentVans(position,occupied){const key=`${position[0].toFixed(6)},${position[1].toFixed(6)}`,index=occupied.get(key)||0;occupied.set(key,index+1);if(!index)return position;const angle=index*2.399963229728653,radius=.00018*Math.ceil(index/6);return [position[0]+Math.sin(angle)*radius,position[1]+Math.cos(angle)*radius/Math.max(.2,Math.cos(position[0]*Math.PI/180))]}
function formatClock(value){const hour=Math.floor(value/60)%24,minutes=Math.floor(value%60);return `${hour%12||12}:${String(minutes).padStart(2,'0')} ${hour<12?'AM':'PM'}`}
function overnightWindows(){const work=Array.from({length:data.dates.length},()=>null);data.routes.forEach(route=>(route.animation||[]).forEach(event=>{if(event.kind!=='travel'&&event.kind!=='reposition')return;const window=work[event.day]||(work[event.day]={start:Infinity,end:-Infinity});window.start=Math.min(window.start,event.start);window.end=Math.max(window.end,event.end)}));const windows=[];for(let day=0;day<work.length-1;day++){if(!work[day]||!work[day+1])continue;const start=day*1440+work[day].end,end=(day+1)*1440+work[day+1].start;if(end>start)windows.push({start,end})}return windows}
function sliderMinute(actual){let removed=0;for(const window of skipNight.checked?overnightWindows():[]){const visibleStart=window.start-removed,duration=window.end-window.start;if(actual<=window.start)break;if(actual<window.end)return visibleStart+(actual-window.start)*60/duration;removed+=duration-60}return actual-removed}
function campaignTime(value){let removed=0;for(const window of skipNight.checked?overnightWindows():[]){const visibleStart=window.start-removed,visibleEnd=visibleStart+60,duration=window.end-window.start;if(value<=visibleStart)break;if(value<visibleEnd)return window.start+(value-visibleStart)*duration/60;removed+=duration-60}return value+removed}
function playbackMultiplier(){for(const window of skipNight.checked?overnightWindows():[]){if(campaignMinute>window.start&&campaignMinute<window.end)return (window.end-window.start)/60}return 1}
function updateTimelineScale(){slider.max=Math.max(0,sliderMinute(data.dates.length*1440-1));slider.value=sliderMinute(campaignMinute)}
function currentTime(){return {day:Math.floor(campaignMinute/1440),minute:campaignMinute%1440}}
function activeEvent(route){const time=currentTime(),events=(route.animation||[]).filter(event=>event.day===time.day);return events.find(event=>time.minute>=event.start&&time.minute<=event.end)||events.find(event=>event.at_depot)}
function isolateVan(vanId){isolateId=vanId;isolation.hidden=!vanId;renderAnimation()}
function renderAnimation(){const time=currentTime(),occupied=new Map();updateTimelineScale();dateLabel.textContent=data.dates[time.day]||`Day ${time.day+1}`;clockLabel.textContent=formatClock(time.minute);animationVans.clearLayers();animationStops.clearLayers();for(const [vanId,entry] of routeById){if(isolateId&&vanId!==isolateId)continue;let event=activeEvent(entry.route);if(!event){const depots=entry.route.stops.filter(stop=>stop.kind&&stop.day<=time.day),depot=depots.at(-1)||entry.route.stops[0];event={kind:'dwell',lat:depot.lat,lon:depot.lon,number:depot.number,at_depot:true}}let position;if(event.kind==='travel'||event.kind==='reposition'){position=locate(event.path,(time.minute-event.start)/Math.max(event.end-event.start,.001))}else position=[event.lat,event.lon];const displayPosition=separateCoincidentVans(position,occupied);if(event.kind==='dwell')L.marker(displayPosition,{icon:numberedPin(event.number,entry.color),interactive:false}).addTo(animationStops);const marker=L.marker(displayPosition,{icon:vanIcon(entry.color,event.at_depot)}).addTo(animationVans);marker.bindPopup(`<b>${esc(vanId)}</b><br>${event.at_depot?'At depot · refilling':event.kind==='dwell'?`Parked at stop ${event.number}`:event.kind==='reposition'?'Relocating to depot':'Travelling'}<br><button data-isolate="${esc(vanId)}">Isolate van</button>`);marker.on('popupopen',popup=>{const button=popup.popup.getElement().querySelector('[data-isolate]');if(button)button.onclick=()=>{isolateVan(vanId);map.closePopup()}})}if(!map.hasLayer(animationVans))animationVans.addTo(map);if(!map.hasLayer(animationStops))animationStops.addTo(map)}
function setMode(animate){animationMode=animate;modeToggle.classList.toggle('animation',animate);modeMap.classList.toggle('active',!animate);modeAnimation.classList.toggle('active',animate);controls.style.display=animate?'block':'none';if(animate){map.removeLayer(staticRoutes);renderAnimation()}else{playing=false;document.querySelector('#play').textContent='▶';map.removeLayer(animationVans);map.removeLayer(animationStops);staticRoutes.addTo(map)}}
function moveDay(delta){campaignMinute=Math.max(0,Math.min(data.dates.length*1440-1,campaignMinute+delta*1440));renderAnimation()}
modeMap.onclick=()=>setMode(false);modeAnimation.onclick=()=>setMode(true);slider.oninput=()=>{campaignMinute=campaignTime(Number(slider.value));renderAnimation()};skipNight.onchange=renderAnimation;document.querySelector('#previous-day').onclick=()=>moveDay(-1);document.querySelector('#next-day').onclick=()=>moveDay(1);document.querySelector('#clear-isolation').onclick=()=>isolateVan(null);
document.querySelector('#play').onclick=()=>{playing=!playing;document.querySelector('#play').textContent=playing?'❚❚':'▶';lastFrame=null;if(playing)requestAnimationFrame(tick)};
function tick(timestamp){if(!playing)return;if(lastFrame!==null){const speed=Number(document.querySelector('#speed').value),elapsed=(timestamp-lastFrame)/1000;campaignMinute+=elapsed*60*speed*playbackMultiplier();if(campaignMinute>data.dates.length*1440-1){campaignMinute=data.dates.length*1440-1;playing=false;document.querySelector('#play').textContent='▶'}renderAnimation()}lastFrame=timestamp;if(playing)requestAnimationFrame(tick)}
setMode(new URLSearchParams(location.search).get('mode')==='animation');
const legend=L.control({position:'bottomleft'});legend.onAdd=()=>{const box=L.DomUtil.create('div','legend');box.innerHTML='<b>Vaccination routes</b><div class="legend-row"><span class="legend-icon"><span class="legend-dot"></span></span>Existing healthcare/depot</div><div class="legend-row"><span class="legend-icon"><svg class="legend-pin" viewBox="0 0 24 34" aria-hidden="true"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg></span>Mobile van</div><div class="legend-row"><span class="legend-icon"><span class="legend-square"></span></span>HRSA MUA/P</div><div class="legend-row"><span class="legend-icon"><span class="legend-line"></span></span>County boundary</div><small>Map: routes and stops<br>Animation: vans follow paths</small>';return box};legend.addTo(map);
</script></body></html>'''
    output.write_text(focus_leaflet_study_area(local_leaflet_basemap(document.replace("__PAYLOAD__", payload).replace("__LAT__", f"{center[0]:.6f}").replace("__LON__", f"{center[1]:.6f}"), edge_path)), encoding="utf-8")
    if not report_progress("Routes", len(ordered_trips), len(ordered_trips)):
        print(f"    Routes: [{'#' * 24}] {len(ordered_trips)}/{len(ordered_trips)}", flush=True)
    return output

def relabel_existing_route_map(
    route_map_html: str | Path,
    schedule_json: str | Path,
    *,
    location_ids: Mapping[str, int],
) -> Path:
    """Update a previously rendered route map to use stable location IDs.

    Older maps already contain the solver's road geometry.  Reusing that
    payload avoids rerunning routing merely to replace sequential pin labels.
    """
    map_path, schedule_path = Path(route_map_html), Path(schedule_json)
    page = map_path.read_text(encoding="utf-8")
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    resolved_ids = dict(location_ids)
    scheduled_sources = {
        str(stop.get("stop_id", "")).removeprefix("stop:").split("#", 1)[0]
        for trip in schedule.get("trips", []) if isinstance(trip, dict)
        for stop in trip.get("stops", []) if isinstance(stop, dict)
    }
    # Historical schedules may include a stop that is absent from the current
    # candidate CSV.  Give it a compact ID too; never retain its old visit
    # sequence number as though that were a place identity.
    next_id = max(resolved_ids.values(), default=0) + 1
    for source_id in sorted(scheduled_sources - set(resolved_ids)):
        resolved_ids[source_id] = next_id
        next_id += 1
    source_by_coordinate: dict[tuple[float, float], int] = {}
    for trip in schedule.get("trips", []):
        if not isinstance(trip, dict):
            continue
        for stop in trip.get("stops", []):
            if not isinstance(stop, dict):
                continue
            source_id = str(stop.get("stop_id", "")).removeprefix("stop:").split("#", 1)[0]
            location_id = resolved_ids.get(source_id)
            if location_id is not None:
                source_by_coordinate[(round(float(stop["latitude"]), 7), round(float(stop["longitude"]), 7))] = location_id
    match = re.search(r"const data=(\{.*\}),map=L\.map", page, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"Route map does not contain an embedded route payload: {map_path}")
    data = json.loads(match.group(1))
    for route in data.get("routes", []):
        for stop in route.get("stops", []):
            if stop.get("kind") in {"depot_start", "depot_return"}:
                stop["number"] = 0
                continue
            key = (round(float(stop["lat"]), 7), round(float(stop["lon"]), 7))
            if (location_id := source_by_coordinate.get(key)) is not None:
                stop["number"] = location_id
                stop["id"] = f"Location {location_id}"
        for event in route.get("animation", []):
            if event.get("at_depot"):
                event["number"] = 0
                continue
            if event.get("kind") == "dwell":
                key = (round(float(event["lat"]), 7), round(float(event["lon"]), 7))
                if (location_id := source_by_coordinate.get(key)) is not None:
                    event["number"] = location_id
                    event["stop_id"] = f"Location {location_id}"
    replacement = "const data=" + json.dumps(data, separators=(",", ":")).replace("</", "<\\/") + ",map=L.map"
    map_path.write_text(page[:match.start()] + replacement + page[match.end():], encoding="utf-8")
    return map_path
