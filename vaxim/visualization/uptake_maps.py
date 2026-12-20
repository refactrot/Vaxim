"""Uptake maps for Vaxim generated artifacts."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from .basemaps import local_leaflet_basemap


def generate_abm_uptake_map(
    events_csv: str | Path,
    summary_json: str | Path,
    *,
    mua_geojson: str | Path | None = None,
    county_boundary_json: str | Path | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """Render every simulated home-to-site uptake trip as a straight canvas line."""

    events_path, summary_path = Path(events_csv), Path(summary_json)
    if not events_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Both ABM events CSV and uptake summary JSON are required")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records:
            boundary = records[0].get("geojson")
    mua_data: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson and Path(mua_geojson).is_file():
        mua_data = json.loads(Path(mua_geojson).read_text(encoding="utf-8"))
    outlets = {
        str(item.get("outlet_id")): (float(item["latitude"]), float(item["longitude"]), str(item.get("label") or "Unnamed MUA parking site"))
        for item in summary.get("outlets", []) if item.get("outlet_id") and item.get("latitude") is not None and item.get("longitude") is not None
    }
    # Match the selected-candidate convention: location IDs are one-based and
    # ordered by the stable internal site key.  The raw key stays out of the UI.
    outlet_items = sorted(outlets.items())
    outlet_index = {outlet_id: index for index, (outlet_id, _) in enumerate(outlet_items)}
    flows: list[list[float | int]] = []
    with events_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            outlet_id = (row.get("outlet_id") or "").strip()
            destination = outlets.get(outlet_id)
            if row.get("outcome") != "dedicated_trip" or destination is None:
                continue
            try:
                flows.append([float(row["home_latitude"]), float(row["home_longitude"]), destination[0], destination[1], int(row["seed"]), outlet_index[outlet_id]])
            except (KeyError, TypeError, ValueError):
                continue
    if not flows:
        raise ValueError("ABM events contain no mappable home-to-site uptake trips; rerun the ABM with home coordinates.")
    points = [(flow[0], flow[1]) for flow in flows] + [(item[0], item[1]) for item in outlets.values()]
    center = (sum(point[0] for point in points) / len(points), sum(point[1] for point in points) / len(points))
    payload = json.dumps({"flows": flows, "outlets": [{"lat": value[0], "lon": value[1], "label": f"Location {index + 1}", "location_id": index + 1, "index": index} for index, (_, value) in enumerate(outlet_items)], "mua": mua_data, "boundary": boundary}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else events_path.with_name("vaccination_uptake_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ABM uptake flows</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#controls{{padding:8px 16px;background:#fff;position:relative;z-index:2}}#map{{height:calc(100vh - 58px);min-height:480px}}.site{{background:transparent;border:0}}</style></head><body><div id="controls"><strong>Simulated home-to-site uptake flows</strong> <label>Seed <select id="seed"><option value="all">All runs</option></select></label></div><div id="map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>const data={payload},map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);const select=document.getElementById('seed'),seeds=[...new Set(data.flows.map(f=>f[4]))].sort((a,b)=>a-b);seeds.forEach(seed=>{{const o=document.createElement('option');o.value=seed;o.textContent='Run '+seed;select.appendChild(o)}});const FlowLayer=L.Layer.extend({{onAdd(map){{this.map=map;this.canvas=L.DomUtil.create('canvas','leaflet-zoom-animated');map.getPanes().overlayPane.appendChild(this.canvas);map.on('moveend zoomend resize',this.redraw,this);this.redraw()}},onRemove(map){{map.getPanes().overlayPane.removeChild(this.canvas);map.off('moveend zoomend resize',this.redraw,this)}},redraw(){{const size=this.map.getSize(),top=this.map.containerPointToLayerPoint([0,0]);this.canvas.width=size.x;this.canvas.height=size.y;L.DomUtil.setPosition(this.canvas,top);const ctx=this.canvas.getContext('2d'),wanted=select.value;ctx.clearRect(0,0,size.x,size.y);ctx.strokeStyle='rgba(23,92,211,.035)';ctx.lineWidth=1;ctx.beginPath();for(const f of data.flows){{if(wanted!=='all'&&String(f[4])!==wanted)continue;const a=this.map.latLngToContainerPoint([f[0],f[1]]),b=this.map.latLngToContainerPoint([f[2],f[3]]);ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y)}}ctx.stroke()}}}});const layer=new FlowLayer().addTo(map);select.onchange=()=>layer.redraw();data.outlets.forEach(site=>{{const icon=L.divIcon({{className:'site',html:'<svg width="24" height="34" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#b42318" stroke="#fff" stroke-width="1.4"/></svg>',iconSize:[24,34],iconAnchor:[12,34]}});L.marker([site.lat,site.lon],{{icon}}).addTo(map).bindPopup(site.label)}});const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const box=L.DomUtil.create('div');box.style.cssText='background:#fff;padding:8px';box.textContent='Blue lines: simulated home-to-site trips · Red pins: selected sites';return box}};legend.addTo(map);</script></body></html>''', encoding="utf-8")
    document = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ABM uptake flows</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{margin:0;font-family:system-ui}#map{height:100vh}.van-pin{background:transparent;border:0}.legend{background:#fff;padding:8px;line-height:1.35}.uptake-controls select{margin-left:4px}</style></head><body><div id="map" aria-label="Synthetic ABM home-to-site uptake flows"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);const control=L.control({position:'bottomleft'});control.onAdd=()=>{const box=L.DomUtil.create('div','legend uptake-controls');box.innerHTML='<b>Simulated home-to-site uptake</b><br><label>Seed <select id="seed"><option value="all">All runs</option></select></label><br><small>Blue lines: uptake trips<br>Blue pins: mobile vaccination sites</small>';L.DomEvent.disableClickPropagation(box);L.DomEvent.disableScrollPropagation(box);return box};control.addTo(map);const select=document.getElementById('seed'),seeds=[...new Set(data.flows.map(f=>f[4]))].sort((a,b)=>a-b);seeds.forEach(seed=>{const option=document.createElement('option');option.value=seed;option.textContent='Run '+seed;select.appendChild(option)});const FlowLayer=L.Layer.extend({onAdd(map){this.map=map;this.canvas=L.DomUtil.create('canvas','leaflet-zoom-animated');map.getPanes().overlayPane.appendChild(this.canvas);map.on('moveend zoomend resize',this.redraw,this);this.redraw()},onRemove(map){map.getPanes().overlayPane.removeChild(this.canvas);map.off('moveend zoomend resize',this.redraw,this)},redraw(){const size=this.map.getSize(),top=this.map.containerPointToLayerPoint([0,0]);this.canvas.width=size.x;this.canvas.height=size.y;L.DomUtil.setPosition(this.canvas,top);const ctx=this.canvas.getContext('2d'),wanted=select.value;ctx.clearRect(0,0,size.x,size.y);ctx.strokeStyle='rgba(23,92,211,.035)';ctx.lineWidth=1;ctx.beginPath();for(const flow of data.flows){if(wanted!=='all'&&String(flow[4])!==wanted)continue;const home=this.map.latLngToContainerPoint([flow[0],flow[1]]),site=this.map.latLngToContainerPoint([flow[2],flow[3]]);ctx.moveTo(home.x,home.y);ctx.lineTo(site.x,site.y)}ctx.stroke()}});const layer=new FlowLayer().addTo(map);select.onchange=()=>layer.redraw();function pinIcon(){const svg='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({className:'van-pin',html:svg,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]})}data.outlets.forEach(site=>L.marker([site.lat,site.lon],{icon:pinIcon()}).addTo(map).bindPopup('Mobile vaccination site: '+site.label));</script></body></html>'''
    output.write_text(document.replace("__PAYLOAD__", payload).replace("__LAT__", f"{center[0]:.6f}").replace("__LON__", f"{center[1]:.6f}"), encoding="utf-8")
    document = r'''<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ABM uptake flows</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}*{box-sizing:border-box}body{margin:0}#map{height:100vh}
#animation-controls{position:fixed;z-index:1000;left:16px;bottom:76px;width:340px;padding:12px;border:1px solid #ffffff20;border-radius:10px;background:#0a1725e8;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px)}.timeline-top{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:13px;font-weight:650}.timeline-buttons{display:flex;align-items:center;gap:5px;margin-top:9px}.timeline-buttons button,.timeline-buttons select{border:1px solid #ffffff20;border-radius:6px;background:#a855f7;color:#e9f2ff;padding:6px 9px;font:inherit;cursor:pointer}.opacity-control{display:flex;align-items:center;gap:6px;flex:1;min-width:0;margin-left:8px;font-size:12px;white-space:nowrap}.opacity-control input{flex:1;min-width:0;width:100%;margin:0;accent-color:#a855f7;cursor:pointer}.stop-marker{background:transparent;border:0}.legend{background:#0a1725e8;color:#e9f2ff;padding:8px;border:1px solid #ffffff20;border-radius:10px;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px);line-height:1.35}
</style></head><body>
<div id="map" aria-label="Synthetic ABM home-to-site uptake flows"></div>
<section id="animation-controls" aria-label="Uptake controls"><div class="timeline-top"><span>Simulated home-to-site uptake</span><strong id="flow-count">All runs</strong></div><div class="timeline-buttons"><select id="seed" aria-label="Simulation seed"><option value="all">All runs</option></select><label class="opacity-control" for="flow-opacity">Opacity<input id="flow-opacity" type="range" min="0" max="1" step="0.01" value="1" aria-label="Uptake line opacity" aria-valuetext="100%"></label></div></section>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>
const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10),colors=['#175cd3','#c4320a','#7a3e9d','#087443','#b42318','#026aa2'];
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);
const muaLayer=L.geoJSON(null,{style:{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}).addTo(map);if(data.boundary){const county={type:'Feature',properties:{},geometry:data.boundary};data.mua.features.forEach(feature=>{try{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}catch(error){console.warn('Unable to clip MUA feature',error)}});L.geoJSON(data.boundary,{style:{color:'#000',weight:3,fillOpacity:0}}).addTo(map)}else muaLayer.addData(data.mua);
const select=document.querySelector('#seed'),flowCount=document.querySelector('#flow-count'),seeds=[...new Set(data.flows.map(flow=>flow[4]))].sort((a,b)=>a-b);seeds.forEach(seed=>{const option=document.createElement('option');option.value=seed;option.textContent='Run '+seed;select.appendChild(option)});
// Keep trips above the geographic shading and below the site markers.
map.createPane('uptakeFlows').style.zIndex=450;
map.getPane('uptakeFlows').style.pointerEvents='none';
map.fitBounds(L.latLngBounds(data.flows.map(flow=>[flow[0],flow[1]])
  .concat(data.outlets.map(site=>[site.lat,site.lon]))),{padding:[24,24],animate:false});
const FlowLayer=L.Layer.extend({
  onAdd(map){
    this.map=map;
    this.canvas=L.DomUtil.create('canvas','leaflet-layer leaflet-zoom-hide');
    this.canvas.style.pointerEvents='none';
    map.getPane('uptakeFlows').appendChild(this.canvas);
    map.on('moveend zoomend resize',this.redraw,this);
    this.redraw();
  },
  onRemove(map){
    this.canvas.remove();
    map.off('moveend zoomend resize',this.redraw,this);
  },
  redraw(){
    const size=this.map.getSize(),top=this.map.containerPointToLayerPoint([0,0]),wanted=select.value;
    const visible=data.flows.filter(flow=>wanted==='all'||String(flow[4])===wanted);
    this.canvas.width=size.x;
    this.canvas.height=size.y;
    L.DomUtil.setPosition(this.canvas,top);
    const ctx=this.canvas.getContext('2d');
    ctx.clearRect(0,0,size.x,size.y);
    // Composite small groups explicitly. One giant translucent path can
    // flatten overlapping trips into a faint tint in Chrome's canvas renderer.
    colors.forEach((color,index)=>{
      ctx.strokeStyle=color;
      ctx.globalAlpha=.12;
      ctx.lineWidth=1;
      ctx.beginPath();
      let pending=0;
      visible.forEach(flow=>{
        if(flow[5]%colors.length!==index)return;
        const home=this.map.latLngToContainerPoint([flow[0],flow[1]]);
        const site=this.map.latLngToContainerPoint([flow[2],flow[3]]);
        ctx.moveTo(home.x,home.y);
        ctx.lineTo(site.x,site.y);
        if(++pending===128){
          ctx.stroke();
          ctx.beginPath();
          pending=0;
        }
      });
      if(pending)ctx.stroke();
    });
    ctx.globalAlpha=1;
    flowCount.textContent=visible.length.toLocaleString()+' trips';
  }
});
const layer=new FlowLayer().addTo(map);
select.onchange=()=>layer.redraw();
const opacity=document.querySelector('#flow-opacity');
opacity.oninput=()=>{
  layer.canvas.style.opacity=opacity.value;
  opacity.setAttribute('aria-valuetext',Math.round(Number(opacity.value)*100)+'%');
};
function numberedPin(number,color){return L.divIcon({className:'stop-marker',iconSize:[30,42],iconAnchor:[15,42],html:`<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${color}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700">${number}</text></svg>`})}
data.outlets.forEach(site=>L.marker([site.lat,site.lon],{icon:numberedPin(site.location_id,colors[site.index%colors.length])}).addTo(map).bindPopup('Mobile vaccination site: '+site.label));
const legend=L.control({position:'bottomleft'});legend.onAdd=()=>{const box=L.DomUtil.create('div','legend');box.innerHTML='Straight-line simulated home-to-site trips<br>Markers use the route-map site palette<br>Purple: MUA/P within county<br>Black: county boundary';L.DomEvent.disableClickPropagation(box);L.DomEvent.disableScrollPropagation(box);return box};legend.addTo(map);
</script></body></html>'''
    output.write_text(document.replace("__PAYLOAD__", payload).replace("__LAT__", f"{center[0]:.6f}").replace("__LON__", f"{center[1]:.6f}"), encoding="utf-8")
    roads = Path(county_boundary_json).with_name(Path(county_boundary_json).name.replace("_boundary.json", "_road_edges.csv")) if county_boundary_json else None
    output.write_text(local_leaflet_basemap(output.read_text(encoding="utf-8"), roads), encoding="utf-8")
    return output

def generate_straight_line_mobility_webgl_map(
    trip_legs_csv: str | Path,
    population_sample_csv: str | Path,
    poi_csv: str | Path,
    *,
    county_boundary_json: str | Path | None = None,
    output_path: str | Path | None = None,
    sample_size: int = 1_000,
) -> Path:
    """Animate a prepared mobility sample between scheduled destinations in straight lines."""

    legs_path, sample_path, pois_path = Path(trip_legs_csv), Path(population_sample_csv), Path(poi_csv)
    if not all(path.is_file() for path in (legs_path, sample_path, pois_path)):
        raise FileNotFoundError("Weekly trip legs, population sample, and POI catalog are required")
    homes: dict[str, tuple[float, float]] = {}
    agent_order: list[str] = []
    with sample_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            agent_id = (row.get("agent_id") or "").strip()
            try:
                homes[agent_id] = (float(row["home_longitude"]), float(row["home_latitude"]))
            except (KeyError, TypeError, ValueError):
                continue
            agent_order.append(agent_id)
    selected_agents = set(agent_order[:sample_size])
    if not selected_agents:
        raise ValueError("The weekly population sample has no mappable home coordinates")
    pois: dict[str, tuple[float, float]] = {}
    with pois_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                pois[row["poi_id"]] = (float(row["longitude"]), float(row["latitude"]))
            except (KeyError, TypeError, ValueError):
                continue

    def coordinates(agent_id: str, poi_id: str) -> tuple[float, float] | None:
        return homes.get(agent_id) if poi_id.startswith("home:") else pois.get(poi_id)

    paths: dict[str, list[list[float | str]]] = {agent_id: [] for agent_id in selected_agents}
    with legs_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            agent_id = (row.get("agent_id") or "").strip()
            if agent_id not in selected_agents:
                continue
            origin = coordinates(agent_id, row.get("origin_poi_id") or "")
            destination = coordinates(agent_id, row.get("destination_poi_id") or "")
            try:
                start = int(float(row.get("day_index") or 0)) * 1440 + int(float(row["departure_minute"]))
                end = int(float(row.get("day_index") or 0)) * 1440 + int(float(row["arrival_minute"]))
            except (KeyError, TypeError, ValueError):
                continue
            if origin is None or destination is None:
                continue
            paths[agent_id].append([start, origin[0], origin[1], row.get("origin_category") or "home"])
            paths[agent_id].append([max(start + 1, end), destination[0], destination[1], row.get("destination_category") or "destination"])
    agents: list[list[object]] = []
    points: list[tuple[float, float]] = []
    for agent_id in agent_order:
        if agent_id not in selected_agents:
            continue
        events = sorted(paths[agent_id], key=lambda item: float(item[0]))
        if len(events) < 2:
            continue
        agents.append([agent_id, events])
        points.extend((float(event[2]), float(event[1])) for event in events)
    if not agents:
        raise ValueError("The prepared weekly trip legs contain no mappable straight-line movements")
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records:
            boundary = records[0].get("geojson")
    center = (sum(latitude for latitude, _ in points) / len(points), sum(longitude for _, longitude in points) / len(points))
    payload = json.dumps({"agents": agents, "boundary": boundary, "scheduled_agents": len(selected_agents)}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else legs_path.with_name("weekly_mobility_webgl.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload_file = output.with_name(f"{output.stem}_data.js")
    # Loading the multi-megabyte schedule from a sibling script keeps the HTML
    # shell responsive while a local file:// viewer parses the payload.
    payload_file.write_text(f"window.__weeklyMobilityData={payload};", encoding="utf-8")
    document = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Weekly mobility map</title><style>:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}html,body,#map{height:100%;margin:0}#map{display:block;width:100%;height:100%;background:#07111d;cursor:grab}#map.dragging{cursor:grabbing}#status,#controls,#legend{position:absolute;z-index:1;background:#0a1725e8;border:1px solid #ffffff20;border-radius:10px;box-shadow:0 8px 30px #0008;padding:10px}#status{top:16px;left:16px;font-weight:650}#controls{bottom:16px;left:16px;display:flex;align-items:center;gap:8px}#legend{right:16px;bottom:16px;color:#cbd9e7;font-size:12px;line-height:1.55}button{border:0;border-radius:6px;background:#a855f7;color:#fff;padding:7px 10px;font:inherit;font-weight:650;cursor:pointer}input{accent-color:#a855f7}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}</style></head><body><canvas id="map" aria-label="Pannable and scroll-zoomable weekly mobility map"></canvas><div id="status">Loading scheduled mobility…</div><div id="controls"><button id="play">Pause</button><button id="restart">Restart</button><label>Speed <input id="speed" type="range" min=".25" max="4" step=".25" value="1"></label><label>Dot size <input id="dot" type="range" min="1" max="12" value="3"></label></div><div id="legend"><b>Weekly mobility activity</b><br><span class="dot" style="background:#2563eb"></span>Home <span class="dot" style="background:#f59e0b"></span>Work/school<br><span class="dot" style="background:#16a34a"></span>Errands <span class="dot" style="background:#dc2626"></span>Recreation/restaurant<br>Drag to pan · scroll to zoom · black: county boundary</div><script src="__PAYLOAD_SCRIPT__"></script><script>const status=document.querySelector('#status'),data=window.__weeklyMobilityData;if(!data){status.textContent='Could not load the local mobility schedule.'}else{const canvas=document.querySelector('#map'),ctx=canvas.getContext('2d'),speed=document.querySelector('#speed'),dot=document.querySelector('#dot'),play=document.querySelector('#play'),events=data.agents.flatMap(a=>a[1]);let running=true,started=performance.now(),paused=0,zoom=10,drag=null;const merc=(lon,lat,z=zoom)=>{const s=256*2**z,x=(lon+180)/360*s,y=(1-Math.log(Math.tan(Math.PI/4+lat*Math.PI/360))/Math.PI)/2*s;return[x,y]},first=events[0],center=merc(first[1],first[2]),color=category=>category==='home'?'#2563eb':/work|school/.test(category)?'#f59e0b':/recreation|restaurant/.test(category)?'#dc2626':'#16a34a',tiles=new Map;function position(agent,minute){const e=agent[1];if(minute<=e[0][0])return[e[0][1],e[0][2],e[0][3]];for(let i=1;i<e.length;i++){const a=e[i-1],b=e[i];if(minute<=b[0]){const f=Math.max(0,Math.min(1,(minute-a[0])/Math.max(1,b[0]-a[0])));return[a[1]+(b[1]-a[1])*f,a[2]+(b[2]-a[2])*f,b[3]]}}const last=e[e.length-1];return[last[1],last[2],last[3]]}function point(lon,lat,w,h){const p=merc(lon,lat),c=mercCenter();return[p[0]-c[0]+w/2,p[1]-c[1]+h/2]}function mercCenter(){return center}function tile(x,y,z){const n=2**z,key=`${z}/${x}/${y}`;if(!tiles.has(key)){const image=new Image();image.crossOrigin='anonymous';image.src=`https://${['a','b','c'][(x+y+n)%3]}.tile.openstreetmap.org/${z}/${(x%n+n)%n}/${y}.png`;image.onload=()=>draw(performance.now());tiles.set(key,image)}return tiles.get(key)}function boundary(coords,w,h){if(!Array.isArray(coords))return;if(typeof coords[0]==='number')return; if(typeof coords[0][0]==='number'){ctx.beginPath();coords.forEach((p,i)=>{const q=point(p[0],p[1],w,h);i?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.stroke()}else coords.forEach(c=>boundary(c,w,h))}function resize(){const r=canvas.getBoundingClientRect(),d=devicePixelRatio;canvas.width=r.width*d;canvas.height=r.height*d;ctx.setTransform(d,0,0,d,0,0)}addEventListener('resize',resize);resize();function draw(now){const r=canvas.getBoundingClientRect(),w=r.width,h=r.height,c=mercCenter(),tileMinX=Math.floor((c[0]-w/2)/256),tileMaxX=Math.floor((c[0]+w/2)/256),tileMinY=Math.max(0,Math.floor((c[1]-h/2)/256)),tileMaxY=Math.min(2**zoom-1,Math.floor((c[1]+h/2)/256));ctx.fillStyle='#d9e5ea';ctx.fillRect(0,0,w,h);for(let y=tileMinY;y<=tileMaxY;y++)for(let x=tileMinX;x<=tileMaxX;x++){const image=tile(x,y,zoom);if(image.complete&&image.naturalWidth)ctx.drawImage(image,x*256-c[0]+w/2,y*256-c[1]+h/2,256,256)}ctx.strokeStyle='#111';ctx.lineWidth=2;const geometry=data.boundary; if(geometry)boundary(geometry.coordinates,w,h);const elapsed=running?paused+(now-started)*Number(speed.value):paused,minute=(elapsed%60000)/60000*10080;for(const agent of data.agents){const p=position(agent,minute),q=point(p[0],p[1],w,h);ctx.fillStyle=color(p[2]);ctx.beginPath();ctx.arc(q[0],q[1],Number(dot.value),0,Math.PI*2);ctx.fill()}requestAnimationFrame(draw)}canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);canvas.classList.add('dragging')});canvas.addEventListener('pointermove',e=>{if(!drag)return;const dx=e.clientX-drag[0],dy=e.clientY-drag[1];center[0]-=dx;center[1]-=dy;drag=[e.clientX,e.clientY]});canvas.addEventListener('pointerup',()=>{drag=null;canvas.classList.remove('dragging')});canvas.addEventListener('wheel',e=>{e.preventDefault();const old=zoom;zoom=Math.max(7,Math.min(15,zoom+(e.deltaY<0?1:-1)));if(zoom!==old){const factor=2**(zoom-old);center[0]*=factor;center[1]*=factor}}, {passive:false});play.onclick=()=>{if(running){paused+=(performance.now()-started)*Number(speed.value);running=false;play.textContent='Play'}else{started=performance.now();running=true;play.textContent='Pause'}};document.querySelector('#restart').onclick=()=>{paused=0;started=performance.now();running=true;play.textContent='Pause'};status.textContent=`Animating ${data.agents.length.toLocaleString()} representative scheduled agents`;requestAnimationFrame(draw)}</script></body></html>'''
    output.write_text(document.replace("__PAYLOAD_SCRIPT__", payload_file.name), encoding="utf-8")
    return output
