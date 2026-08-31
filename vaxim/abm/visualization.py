"""Road-routed WebGL viewer for :mod:`vaxim.abm` tick output.

The generated HTML uses MapLibre and deck.gl from their public CDNs. Serve its
directory over HTTP (for example ``python -m http.server``) so the browser can
load the adjacent JSON payload.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import sys
import types
from contextlib import contextmanager
from collections import defaultdict
from pathlib import Path

from vaxim.routing import NoPathError, load_road_graph
from vaxim.progress import report_progress, report_status

from .sampling import representative_agent_ids

STATE_COLORS = {
    "Susceptible": [37, 99, 235], "Exposed": [245, 158, 11],
    "Infectious": [220, 38, 38], "Infected": [220, 38, 38],
    "Recovered": [22, 163, 74], "Dead": [17, 24, 39],
}
STATE_INDEX = {"Susceptible": 0, "Exposed": 1, "Infected": 2, "Infectious": 2, "Recovered": 3, "Dead": 4}


def _progress(label: str, current: int, total: int) -> None:
    total = max(1, total)
    if report_progress(label, current, total):
        return
    if current != total and current % max(1, total // 100) != 0:
        return
    width, fraction = 28, min(1.0, current / total)
    bar = "#" * round(width * fraction) + "-" * (width - round(width * fraction))
    print(f"\r{label}: [{bar}] {current:,}/{total:,} ({fraction:.0%})", end="\n" if current >= total else "", flush=True)


def _number(value: object) -> float | None:
    try:
        result = float(str(value).strip())
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _assip_script_modules():
    """Load the unmodified ASSIP-26 path builder and WebGL renderer."""
    root = Path(os.environ.get("ASSIP_26_ROOT", Path(__file__).resolve().parents[3] / "ASSIP-26"))
    scripts = root / "scripts"
    if not (scripts / "render_tick_webgl.py").is_file():
        raise FileNotFoundError("ASSIP-26 renderer was not found; set ASSIP_26_ROOT to its repository path")
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    # The exact renderer uses alive-progress only for terminal cosmetics. Keep
    # it runnable in an existing Vaxim environment before dependencies refresh.
    if "alive_progress" not in sys.modules:
        try:
            import alive_progress  # noqa: F401
        except ModuleNotFoundError:
            fallback = types.ModuleType("alive_progress")
            @contextmanager
            def alive_bar(_total, *args, **kwargs):
                yield lambda: None
            fallback.alive_bar = alive_bar
            sys.modules["alive_progress"] = fallback
    def load(name: str):
        spec = importlib.util.spec_from_file_location(name, scripts / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        # ASSIP asks csv for ``sys.maxsize`` at import time.  On Windows that
        # value exceeds the C-long accepted by csv.field_size_limit, so retain
        # ASSIP's behaviour with the platform's largest accepted value.
        original_field_size_limit = csv.field_size_limit

        def windows_safe_field_size_limit(limit=None):
            try:
                return original_field_size_limit(limit)
            except OverflowError:
                return original_field_size_limit(2**31 - 1)

        sys.modules[name] = module
        csv.field_size_limit = windows_safe_field_size_limit
        try:
            spec.loader.exec_module(module)
        finally:
            csv.field_size_limit = original_field_size_limit
        return module
    return load("generate_agent_paths_fast"), load("render_tick_webgl")


def _assip_network_files(road_edges_path: Path, output: Path) -> tuple[Path, Path]:
    """Adapt Vaxim road edges to the exact CSV contract ASSIP's router reads."""
    with road_edges_path.open(newline="", encoding="utf-8-sig") as source:
        fields = set(csv.DictReader(source).fieldnames or ())
    if {"from_node", "to_node", "length_m"}.issubset(fields):
        nodes_path = road_edges_path.with_name("need_webgl_nodes.csv")
        if not nodes_path.is_file():
            raise FileNotFoundError(f"Pre-adapted road edges require adjacent node coordinates: {nodes_path}")
        return nodes_path, road_edges_path
    nodes: dict[str, tuple[str, str]] = {}
    edges_path, nodes_path = output / "need_webgl_edges.csv", output / "need_webgl_nodes.csv"
    with road_edges_path.open(newline="", encoding="utf-8-sig") as source, edges_path.open("w", newline="", encoding="utf-8") as destination:
        reader = csv.DictReader(source); writer = csv.DictWriter(destination, fieldnames=["from_node", "to_node", "length_m"]); writer.writeheader()
        for row in reader:
            origin, target = row["from_node_id"], row["to_node_id"]
            nodes.setdefault(origin, (row["from_longitude"], row["from_latitude"]))
            nodes.setdefault(target, (row["to_longitude"], row["to_latitude"]))
            writer.writerow({"from_node": origin, "to_node": target, "length_m": row["length_meters"]})
    with nodes_path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=["node_id", "lon", "lat"]); writer.writeheader()
        writer.writerows({"node_id": node_id, "lon": lon, "lat": lat} for node_id, (lon, lat) in nodes.items())
    return nodes_path, edges_path


def _representative_tick_trace(ticks_path: Path, population_path: Path, output: Path, max_agents: int, seed: int) -> Path:
    """Stream just the representative Vaxim agents into an ASSIP-ready trace."""
    selected = representative_agent_ids(population_path, max_agents, seed)
    sampled_path = output / "need_webgl_sample_ticks.csv"
    with ticks_path.open(newline="", encoding="utf-8-sig") as source, sampled_path.open("w", newline="", encoding="utf-8") as destination:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "agent_id" not in reader.fieldnames:
            raise ValueError(f"{ticks_path} must contain an agent_id column")
        writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            if str(row.get("agent_id") or "").strip() in selected:
                writer.writerow(row)
    return sampled_path


def _yes_no(value: object) -> str:
    return "Yes" if str(value or "").strip().lower() in {"1", "1.0", "true", "yes"} else "No"


def _read_vaxim_card_demographics(population_path: Path, agent_ids: set[str]) -> dict[str, list[str]]:
    """Translate Vaxim population fields into the compact ASSIP click-card payload."""
    demographics: dict[str, list[str]] = {}
    with population_path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if "agent_id" not in (reader.fieldnames or []):
            raise ValueError(f"{population_path} is missing required column: agent_id")
        for row in reader:
            agent_id = str(row.get("agent_id") or "").strip()
            if agent_id not in agent_ids:
                continue
            sex = str(row.get("sex") or "Unknown").strip().replace("_", " ").title() or "Unknown"
            race = str(row.get("race_ethnicity") or "Unknown").strip().replace("_", " ").title() or "Unknown"
            age = str(row.get("age_group") or "Unknown").strip() or "Unknown"
            education = str(row.get("education") or "").strip().lower()
            income = str(row.get("household_income") or "Unknown").strip().replace("_", " ").title() or "Unknown"
            demographics[agent_id] = [
                _yes_no(row.get("vaccinated")),
                sex,
                race,
                age,
                "Yes" if "bachelor" in education or "graduate" in education else "No",
                income,
                _yes_no(row.get("health_insured")),
            ]
            if len(demographics) == len(agent_ids):
                break
    return demographics


def _apply_vaxim_card_demographics(output: Path, population_path: Path) -> None:
    """Keep ASSIP's card UI while supplying Vaxim's actual demographic values."""
    data_path = output.with_suffix(".json")
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    agent_ids = {str(agent[0]) for agent in payload.get("agents", [])}
    payload["demographics"] = _read_vaxim_card_demographics(population_path, agent_ids)
    data_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    source = """['Vaccine', 'Depression', 'Sex', 'Race', 'Age bracket', \"Bachelor's\", 'Income', 'Health insured']
          .forEach((label, index) => addAgentRow(rows, label, values[index]));"""
    replacement = """[['Vaccinated', 0], ['Sex', 1], ['Race', 2], ['Age bracket', 3], [\"Bachelor's\", 4], ['Income', 5], ['Health insured', 6]]
          .forEach(([label, index]) => addAgentRow(rows, label, values[index]));"""
    html = output.read_text(encoding="utf-8")
    if source not in html:
        raise RuntimeError("Could not locate the ASSIP demographic-card rows to adapt")
    output.write_text(html.replace(source, replacement, 1), encoding="utf-8")


def _apply_vaxim_widget_theme(output: Path) -> None:
    """Apply Vaxim's shared map-widget theme to the ASSIP-generated viewer."""

    document = output.read_text(encoding="utf-8")
    theme = """<style id=\"vaxim-widget-theme\">
:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}
body{font-family:system-ui,sans-serif!important;color:#e9f2ff}
#status,#controls,#legend,#dashboard,#agent-card{position:absolute!important;z-index:10002!important;background:#0a1725e8!important;color:#e9f2ff!important;border:1px solid #ffffff20!important;border-radius:10px!important;box-shadow:0 8px 30px #0008!important;backdrop-filter:blur(8px)}
#status,#controls,#legend,#dashboard,#agent-card,button,input,select{font-family:system-ui,sans-serif!important}
button{background:#a855f7!important;color:#e9f2ff!important;border:1px solid #ffffff20!important;border-radius:6px!important}
button:hover{background:#a855f7!important;filter:brightness(1.12)}button:disabled{opacity:.5;cursor:not-allowed}
select{background:#18334b!important;color:#e9f2ff!important;border:1px solid #ffffff20!important;border-radius:6px!important}
input[type=range]{accent-color:#a855f7}#progress{color:#a9bed2!important}.legend-title{color:#e9f2ff}.legend-item{color:#cbd9e7}.legend-swatch{border-color:#ffffff55!important}
#agent-card .close{color:#e9f2ff!important}#agent-card dt,#agent-card .muted{color:#a9bed2!important}#agent-card dd{color:#e9f2ff!important}
/* Site pins use z-index:10000. Keep all controls on top, with click popups just below them. */
.maplibregl-popup{z-index:10001!important}.maplibregl-popup-content{background:#101827!important;color:#e9f2ff!important;border:1px solid #ffffff20!important;border-radius:10px!important;box-shadow:0 8px 30px #000!important}.maplibregl-popup-tip{border-top-color:#101827!important;border-bottom-color:#101827!important}
#color-mode-widget{position:fixed;z-index:10002!important;isolation:isolate;left:50%;bottom:24px;display:flex;align-items:center;width:260px;padding:6px;background:#8b3df0!important;border:0!important;border-radius:999px!important;box-shadow:0 8px 30px #0008!important;transform:translateX(-50%)}#color-mode-widget::before{content:'';position:absolute;z-index:-1;pointer-events:none;inset:6px auto 6px 6px;width:calc(50% - 6px);border-radius:999px;background:#fff;box-shadow:0 3px 10px #0002;transform:translateX(0);transition:transform .28s cubic-bezier(.2,.8,.2,1)}#color-mode-widget.vaccination-mode::before{transform:translateX(100%)}#color-mode-widget button{position:relative;z-index:1;pointer-events:auto;width:50%!important;margin:0!important;padding:10px 8px!important;border:0!important;border-radius:999px!important;background:transparent!important;color:#fff!important;font-size:14px;font-weight:650;transition:color .22s ease,transform .22s ease}#color-mode-widget button:hover{filter:none!important;transform:translateY(-1px)}#color-mode-widget button.active{background:transparent!important;color:#8b3df0!important}@media(max-width:900px){#color-mode-widget{bottom:94px;width:250px}}
</style>"""
    if 'id="vaxim-widget-theme"' in document:
        start = document.index('<style id="vaxim-widget-theme">')
        end = document.index("</style>", start) + len("</style>")
        document = document[:start] + theme + document[end:]
    elif "</head>" in document:
        document = document.replace("</head>", theme + "</head>", 1)
    else:
        raise ValueError(f"ABM viewer has no HTML head to theme: {output}")
    document = document.replace(
        "chartContext.fillStyle = '#334155'; chartContext.fillText(label, legendX + 13, legendY + 8);",
        "chartContext.fillStyle = '#e9f2ff'; chartContext.fillText(label, legendX + 13, legendY + 8);",
    )
    document = document.replace("chartContext.strokeStyle = '#0f172a';", "chartContext.strokeStyle = '#fff';")
    output.write_text(document, encoding="utf-8")


def _load_ticks(path: Path, max_agents: int | None, tick_minutes: int, selected_agent_ids: set[str] | None = None) -> tuple[dict[str, list[dict]], list[list[int]]]:
    """Stream tick CSV data, limiting rendered agents but retaining full SEIRD counts."""
    selected: set[str] = set(selected_agent_ids or ())
    rows: dict[str, list[dict]] = defaultdict(list)
    counts: dict[int, list[int]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"tick", "agent_id", "disease_state", "lat", "lon"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(sorted(missing))}")
        for row in reader:
            tick = _number(row.get("tick")); lat, lon = _number(row.get("lat")), _number(row.get("lon"))
            if tick is None:
                continue
            tick_int, state = int(tick), (row.get("disease_state") or "Unknown").strip() or "Unknown"
            position = STATE_INDEX.get(state)
            if position is not None:
                counts.setdefault(tick_int, [0, 0, 0, 0, 0])[position] += 1
            agent_id = str(row.get("agent_id") or "").strip()
            if not agent_id or lat is None or lon is None:
                continue
            if selected_agent_ids is not None:
                include = agent_id in selected
            else:
                include = max_agents is None or agent_id in selected or len(selected) < max_agents
            if include:
                selected.add(agent_id)
                rows[agent_id].append({"tick": tick_int, "point": [round(lon, 8), round(lat, 8)], "state": state, "activity": row.get("location_category") or "Unknown"})
    if not rows:
        raise ValueError(f"No valid tick positions found in {path}")
    series = [[tick, tick * tick_minutes, *counts[tick]] for tick in sorted(counts)]
    return rows, series


def load_seird_counts(path: str | Path) -> list[list[int]]:
    """Load full-population aggregate counts written beside sampled tick traces."""
    series: list[list[int]] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"tick", "minute", "susceptible", "exposed", "infectious", "recovered", "dead"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing SEIRD columns: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                series.append([int(float(row[field])) for field in ("tick", "minute", "susceptible", "exposed", "infectious", "recovered", "dead")])
            except (TypeError, ValueError):
                continue
    if not series:
        raise ValueError(f"No valid SEIRD rows found in {path}")
    return series


def _road_path(graph, start: list[float], end: list[float]) -> list[list[float]]:
    """Return a directed-road path, falling back to a straight link if disconnected."""
    try:
        nodes, _ = graph.shortest_path((start[1], start[0]), (end[1], end[0]))
        return [[graph.nodes[node][1], graph.nodes[node][0]] for node in nodes]
    except NoPathError:
        return [start, end]


def _route_agent_ticks(graph, raw: list[dict]) -> dict:
    raw = sorted(raw, key=lambda item: item["tick"])
    path: list[list[float]] = [raw[0]["point"]]
    ticks, states, activities = [raw[0]["tick"]], [raw[0]["state"]], [raw[0]["activity"]]
    previous = raw[0]
    for current in raw[1:]:
        if current["point"] == previous["point"]:
            path.append(current["point"]); ticks.append(current["tick"]); states.append(current["state"]); activities.append(current["activity"])
        else:
            road = _road_path(graph, previous["point"], current["point"])
            for index, point in enumerate(road[1:], 1):
                fraction = index / max(1, len(road) - 1)
                path.append(point)
                ticks.append(round(previous["tick"] + (current["tick"] - previous["tick"]) * fraction, 6))
                states.append(current["state"])
                activities.append("travelling" if index < len(road) - 1 else current["activity"])
        previous = current
    return {"path": path, "ticks": ticks, "states": states, "activities": activities}


def _html(data_name: str, center: list[float]) -> str:
    # Keep the application self-contained other than pinned browser libraries and map tiles.
    return f"""<!doctype html>
<html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">
<link href=\"https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css\" rel=\"stylesheet\"><style>
html,body,#map{{margin:0;width:100%;height:100%;font:14px system-ui}}#panel{{position:fixed;z-index:2;top:12px;left:12px;width:310px;padding:12px;background:#fffefeed;border-radius:8px;box-shadow:0 1px 8px #0005}}#chart{{width:100%;height:130px;border-top:1px solid #ddd;margin-top:8px}}input,select,button{{width:100%;margin-top:6px}}#status{{font-weight:600;margin:6px 0}}.legend{{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 4px 0 10px}}
</style></head><body><div id=\"map\"></div><section id=\"panel\"><strong>Need-based ABM</strong><div id=\"status\"></div><button id=\"play\">Pause</button><input id=\"timeline\" type=\"range\" min=\"0\" value=\"0\"><select id=\"agents\"><option value=\"\">Select an agent to follow</option></select><button id=\"follow\" disabled>Follow selected agent</button><div id=\"legend\"></div><canvas id=\"chart\" width=\"600\" height=\"240\" title=\"Click to scrub simulation time\"></canvas><small>Click an agent or choose one above. Click the SEIRD chart to scrub.</small></section>
<script src=\"https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js\"></script><script src=\"https://unpkg.com/deck.gl@8.9.36/dist.min.js\"></script><script>
const DATA_URL={json.dumps(data_name)}; const COLORS={json.dumps(STATE_COLORS)}; let data, map, overlay, frame=0, playing=true, followed=null, selected=null;
const lerp=(a,b,t)=>a+(b-a)*t;
function pointAt(agent,tick){{const ts=agent.ticks;let i=ts.findIndex(x=>x>=tick);if(i<0)i=ts.length-1;if(i===0)return [...agent.path[0],agent.states[0],agent.activities[0]];const p=(tick-ts[i-1])/Math.max(1e-9,ts[i]-ts[i-1]);return [lerp(agent.path[i-1][0],agent.path[i][0],p),lerp(agent.path[i-1][1],agent.path[i][1],p),agent.states[i],agent.activities[i]];}}
function render(){{const tick=lerp(data.tickRange[0],data.tickRange[1],frame/1000);const points=Object.entries(data.agents).map(([id,a])=>{{const p=pointAt(a,tick);return {{id,position:p.slice(0,2),state:p[2],activity:p[3]}}}});overlay.setProps({{layers:[new deck.PathLayer({{id:'routes',data:Object.entries(data.agents),getPath:d=>d[1].path,getColor:[50,50,50,30],widthMinPixels:1,pickable:false}}),new deck.ScatterplotLayer({{id:'agents',data:points,getPosition:d=>d.position,getFillColor:d=>COLORS[d.state]||[124,58,237],getRadius:55,radiusMinPixels:4,pickable:true,onClick:info=>select(info.object?.id)}})]}});const current=Math.round(tick);document.querySelector('#status').textContent=`Tick ${{current}} · ${{points.length}} displayed agents`;document.querySelector('#timeline').value=frame;drawChart(tick);if(followed){{const hit=points.find(p=>p.id===followed);if(hit)map.jumpTo({{center:hit.position}});}}}}
function select(id){{if(!id)return;selected=id;document.querySelector('#agents').value=id;const b=document.querySelector('#follow');b.disabled=false;b.textContent=followed===id?'Stop following':'Follow selected agent';}}
function drawChart(tick){{const c=document.querySelector('#chart'),x=c.getContext('2d'),s=data.seirdSeries,w=c.width,h=c.height;x.clearRect(0,0,w,h);if(!s.length)return;const max=Math.max(1,...s.flatMap(d=>d.slice(2))),min=s[0][0],end=s.at(-1)[0],cols=['#2563eb','#f59e0b','#dc2626','#16a34a','#111827'];x.font='12px system-ui';x.fillText('SEIRD — click to scrub',6,14);for(let k=0;k<5;k++){{x.strokeStyle=cols[k];x.beginPath();s.forEach((d,i)=>{{const px=20+(d[0]-min)/Math.max(1,end-min)*(w-25),py=h-18-d[k+2]/max*(h-38);i?x.lineTo(px,py):x.moveTo(px,py)}});x.stroke();}}const px=20+(tick-min)/Math.max(1,end-min)*(w-25);x.strokeStyle='#fff';x.beginPath();x.moveTo(px,18);x.lineTo(px,h-18);x.stroke();}}
function loop(){{if(playing){{frame=(frame+1)%1001;render();}}requestAnimationFrame(loop);}}
fetch(DATA_URL).then(r=>r.json()).then(d=>{{data=d;document.querySelector('#timeline').max=1000;const selectBox=document.querySelector('#agents');Object.keys(data.agents).sort((a,b)=>Number(a)-Number(b)).forEach(id=>selectBox.add(new Option(`Agent ${{id}}`,id)));document.querySelector('#legend').innerHTML=Object.entries(COLORS).map(([s,c])=>`<span class=legend style=\"background:rgb(${{c}})\"></span>${{s}}`).join('');map=new maplibregl.Map({{container:'map',style:'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json',center:{json.dumps(center)},zoom:12}});map.on('load',()=>{{overlay=new deck.MapboxOverlay({{interleaved:false,layers:[]}});map.addControl(overlay);render();loop();}});document.querySelector('#timeline').oninput=e=>{{frame=+e.target.value;render();}};document.querySelector('#play').onclick=e=>{{playing=!playing;e.target.textContent=playing?'Pause':'Play';}};selectBox.onchange=e=>select(e.target.value);document.querySelector('#follow').onclick=()=>{{followed=followed===selected?null:selected;select(selected);}};document.querySelector('#chart').onclick=e=>{{const r=e.target.getBoundingClientRect();frame=Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*1000);render();}};}});
</script></body></html>"""


def _add_vaccination_markers(output: Path, outlets) -> None:
    """Add numbered purple vaccination-site teardrops without altering ASSIP controls."""
    # Keep the identifier in step with the route and uptake maps: selected
    # candidate sites are numbered by their stable internal key, while raw OSM
    # keys remain out of the displayed map.
    sites = [
        {
            "id": outlet.outlet_id,
            "label": outlet.label or outlet.outlet_id,
            "number": number,
            "longitude": outlet.longitude,
            "latitude": outlet.latitude,
        }
        for number, outlet in enumerate(sorted(outlets, key=lambda outlet: outlet.outlet_id), start=1)
    ]
    if not sites:
        return
    document = output.read_text(encoding="utf-8")
    marker_script = f"""const vaximVaccinationSites={json.dumps(sites)};map.on('load',()=>vaximVaccinationSites.forEach(site=>{{const pin=document.createElement('div');pin.title=`Route ${{site.number}}: ${{site.label}}`;pin.style.cssText='width:40px;height:50px;cursor:pointer;z-index:10000;pointer-events:auto';pin.innerHTML=`<svg viewBox="0 0 40 50" width="40" height="50" aria-hidden="true" style="filter:drop-shadow(0 2px 4px rgba(0,0,0,.45))"><path d="M20 2C10.1 2 2 10.1 2 20c0 13.5 18 28 18 28s18-14.5 18-28C38 10.1 29.9 2 20 2z" fill="#a855f7" stroke="white" stroke-width="3"/><circle cx="20" cy="20" r="8" fill="white"/><text x="20" y="24" text-anchor="middle" font-family="system-ui,sans-serif" font-size="10" font-weight="700" fill="#111827">${{site.number}}</text></svg>`;const marker=new maplibregl.Marker({{element:pin,anchor:'bottom'}}).setLngLat([site.longitude,site.latitude]).setPopup(new maplibregl.Popup({{offset:28}}).setHTML(`<strong>Route ${{site.number}}</strong><br>${{site.label}}`)).addTo(map);marker.getElement().style.zIndex='10000';}}));"""
    anchor = "    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');"
    if anchor not in document:
        raise ValueError(f"ASSIP viewer map anchor was not found: {output}")
    existing_start = document.find("const vaximVaccinationSites=")
    if existing_start >= 0:
        # Updating an existing artifact should replace its marker layer, rather
        # than stack an old unnumbered layer underneath the new one.
        document = document[:existing_start] + marker_script + document[document.index(anchor, existing_start):]
    else:
        document = document.replace(anchor, marker_script + "\n" + anchor, 1)
    output.write_text(document, encoding="utf-8")


def _add_mua_and_county_boundary(output: Path, mua_geojson: str | Path | None, county_boundary_json: str | Path | None) -> None:
    """Draw county-clipped MUA/P polygons and the county outline in the ABM viewer."""

    if not mua_geojson and not county_boundary_json:
        return
    mua: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson and Path(mua_geojson).is_file():
        mua = json.loads(Path(mua_geojson).read_text(encoding="utf-8"))
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records and isinstance(records[0], dict):
            boundary = records[0].get("geojson")
    if not mua and not boundary:
        return
    document = output.read_text(encoding="utf-8")
    if "@turf/turf" not in document:
        document = document.replace("</head>", '<script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script></head>', 1)
    overlay_script = f"""const vaximMua={json.dumps(mua, separators=(',', ':'))},vaximCounty={json.dumps(boundary, separators=(',', ':'))};map.on('load',()=>{{const features=vaximCounty?vaximMua.features.flatMap(feature=>{{try{{const clipped=turf.intersect(feature,{{type:'Feature',properties:{{}},geometry:vaximCounty}});return clipped?[clipped]:[]}}catch(error){{console.warn('Unable to clip MUA feature',error);return[]}}}}):vaximMua.features;map.addSource('vaxim-mua',{{type:'geojson',data:{{type:'FeatureCollection',features}}}});map.addLayer({{id:'vaxim-mua-fill',type:'fill',source:'vaxim-mua',paint:{{'fill-color':'#b65fcf','fill-opacity':.16}}}});map.addLayer({{id:'vaxim-mua-line',type:'line',source:'vaxim-mua',paint:{{'line-color':'#7a3e9d','line-width':2}}}});if(vaximCounty){{map.addSource('vaxim-county',{{type:'geojson',data:{{type:'Feature',properties:{{}},geometry:vaximCounty}}}});map.addLayer({{id:'vaxim-county-line',type:'line',source:'vaxim-county',paint:{{'line-color':'#000','line-width':3}}}})}}}});"""
    anchor = "    map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'top-right');"
    if anchor not in document:
        raise ValueError(f"ASSIP viewer map anchor was not found: {output}")
    output.write_text(document.replace(anchor, overlay_script + "\n" + anchor, 1), encoding="utf-8")


def _add_vaccination_chart(document: str) -> str:
    """Switch the chart with the palette while preserving ASSIP's scrubber."""
    document = document.replace(
        "demographics, dailyRationales, vaccinationTicks } = data;",
        "demographics, dailyRationales, vaccinationTicks, vaccinationPopulation } = data;",
    )
    document = document.replace("vaccinated: [22, 163, 74]", "vaccinated: [168, 85, 247]")
    document = document.replace("vaccinated: '#16a34a'", "vaccinated: '#a855f7'")
    document = document.replace("['Vaccinated', '#16a34a',", "['Vaccinated', '#a855f7',")
    document = document.replace("chartContext.strokeStyle = '#0f172a';", "chartContext.strokeStyle = '#fff';")
    if "const vaccinationSeries" not in document:
        state_anchor = "    let currentSimulationTick = 0;"
        if state_anchor not in document:
            raise RuntimeError("Could not locate the vaccination chart simulation state")
        document = document.replace(state_anchor, state_anchor + """
    const vaccinationSeries = seirdSeries.map((row) => {
      const vaccinated = Object.values(vaccinationTicks ?? {}).reduce((count, tick) => count + (Number(tick) <= row[0] ? 1 : 0), 0);
      return [row[0], Math.max(0, Number(vaccinationPopulation) - vaccinated), vaccinated];
    });""", 1)
    widget_mode_line = "      document.getElementById('color-mode-widget').classList.toggle('vaccination-mode', vaccinationView);"
    if widget_mode_line not in document:
        document = document.replace(
            "      document.body.classList.toggle('vaccination-view', vaccinationView);",
            "      document.body.classList.toggle('vaccination-view', vaccinationView);\n" + widget_mode_line,
        )
    document = document.replace(widget_mode_line + "\n" + widget_mode_line, widget_mode_line)
    if "function drawVaccinationChart" in document:
        return document
    anchor = "\n    function updateDashboard(progressValue) {"
    if anchor not in document:
        raise RuntimeError("Could not locate the ASSIP SEIRD chart dashboard update")
    chart = r'''
    function drawVaccinationChart(currentIndex) {
      const width = chart.width, height = chart.height;
      const pad = { left: 34, right: 8, top: 32, bottom: 76 };
      chartContext.clearRect(0, 0, width, height);
      if (!vaccinationSeries.length) return;
      const maxCount = Math.max(1, ...vaccinationSeries.flatMap(row => row.slice(1)));
      const x = index => pad.left + index * (width - pad.left - pad.right) / Math.max(1, vaccinationSeries.length - 1);
      const y = count => height - pad.bottom - count * (height - pad.top - pad.bottom) / maxCount;
      chartContext.font = '20px Arial'; chartContext.fillStyle = '#e9f2ff';
      chartContext.fillText('Vaccination by simulation tick', pad.left, 20);
      chartContext.strokeStyle = '#cbd5e1'; chartContext.lineWidth = 1;
      chartContext.beginPath(); chartContext.moveTo(pad.left, pad.top); chartContext.lineTo(pad.left, height - pad.bottom); chartContext.lineTo(width - pad.right, height - pad.bottom); chartContext.stroke();
      chartContext.fillText(String(maxCount), 2, pad.top + 6); chartContext.fillText('0', 18, height - pad.bottom + 5);
      [['Unvaccinated', '#fff', 1], ['Vaccinated', '#a855f7', 2]].forEach(([label, color, column]) => {
        chartContext.strokeStyle = color; chartContext.lineWidth = 3; chartContext.beginPath();
        vaccinationSeries.forEach((row, index) => {
          if (index === 0) chartContext.moveTo(x(index), y(row[column]));
          else chartContext.lineTo(x(index), y(row[column]));
        });
        chartContext.stroke();
      });
      chartContext.strokeStyle = '#fff'; chartContext.lineWidth = 4; chartContext.beginPath(); chartContext.moveTo(x(currentIndex), pad.top); chartContext.lineTo(x(currentIndex), height - pad.bottom); chartContext.stroke();
      chartContext.font = '18px Arial';
      [['Unvaccinated', '#fff', 34], ['Vaccinated', '#a855f7', 220]].forEach(([label, color, legendX]) => {
        const legendY = height - 40;
        chartContext.fillStyle = color; chartContext.fillRect(legendX, legendY, 9, 9);
        chartContext.fillStyle = '#e9f2ff'; chartContext.fillText(label, legendX + 13, legendY + 8);
      });
    }

    function drawActiveChart(currentIndex) {
      if (colorMode === 'vaccination') drawVaccinationChart(currentIndex);
      else drawSeirdChart(currentIndex);
    }
'''
    document = document.replace(anchor, "\n" + chart + anchor, 1)
    document = document.replace("      drawSeirdChart(index);", "      drawActiveChart(index);")
    return document


def _add_vaccination_color_mode(output: Path, population_path: Path | None = None) -> None:
    """Add a disease/vaccination palette toggle to the unmodified ASSIP viewer."""
    data_path = output.with_suffix(".json")
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    demographics = payload.get("demographics") or {}
    vaccination_ticks: dict[str, float] = {}
    event_ticks: dict[str, float] = {}
    population_ids: set[str] = set()
    if population_path is not None:
        with population_path.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                agent_id = str(row.get("agent_id") or "").strip()
                if not agent_id:
                    continue
                population_ids.add(agent_id)
    events_path = output.parent / "integrated_seed" / "integrated_vaccination_events.csv"
    if events_path.is_file():
        with events_path.open(newline="", encoding="utf-8") as source:
            for row in csv.DictReader(source):
                agent_id = str(row.get("agent_id") or "").strip()
                day = _number(row.get("day"))
                if agent_id and day is not None:
                    # Vaccination appointments depart at noon.  Preserve an
                    # exact arrival tick below when the routed trace has one.
                    event_ticks.setdefault(agent_id, day * 24 + 12)
    for agent_id, tick in event_ticks.items():
        vaccination_ticks.setdefault(agent_id, tick)
    for agent in payload.get("agents", []):
        if len(agent) < 5:
            continue
        agent_id = str(agent[0])
        activities, ticks = agent[2] or [], agent[4] or []
        for index, activity in enumerate(activities):
            if str(activity).strip().lower() == "vaccinating":
                vaccination_ticks[agent_id] = float(ticks[min(index, len(ticks) - 1)]) if ticks else 0
                break
        else:
            if agent_id in event_ticks:
                vaccination_ticks[agent_id] = event_ticks[agent_id]
    payload["vaccinationTicks"] = vaccination_ticks
    payload["vaccinationPopulation"] = len(population_ids) or sum(payload.get("seirdSeries", [[0, 0]])[0][2:])
    data_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    document = output.read_text(encoding="utf-8")
    old_toggle = '''    <div class="color-toggle" role="group" aria-label="Agent color scheme">
      <button id="disease-colors" class="active" type="button" aria-pressed="true">Disease</button>
      <button id="vaccination-colors" type="button" aria-pressed="false">Vaccination</button>
    </div>
'''
    toggle = '''  <div id="color-mode-widget" role="group" aria-label="Agent color scheme">
    <button id="disease-colors" class="active" type="button" aria-pressed="true">Disease</button>
    <button id="vaccination-colors" type="button" aria-pressed="false">Vaccination</button>
  </div>
'''
    has_existing_color_mode = "const diseaseColorsButton" in document
    if old_toggle in document:
        document = document.replace(old_toggle, "", 1)
    document = re.sub(r'  <div id="color-mode-widget" role="group" aria-label="Agent color scheme">\n.*?\n  </div>\n', "", document, flags=re.DOTALL)
    widget_anchor = '  </div>\n  <div id="legend">'
    if widget_anchor not in document:
        raise RuntimeError("Could not locate the ASSIP viewer controls for the separate color-mode widget")
    document = document.replace(widget_anchor, '  </div>\n' + toggle + '  <div id="legend">', 1)
    if has_existing_color_mode:
        document = document.replace(
            "    const vaccinationColors = { unvaccinated: '#dc2626', vaccinated: '#16a34a' };",
            "    const vaccinationColors = { unvaccinated: [17, 24, 39], vaccinated: [168, 85, 247] };\n    const vaccinationLegendColors = { unvaccinated: '#111827', vaccinated: '#a855f7' };",
            1,
        )
        document = document.replace(
            "[{ state: 'Unvaccinated', color: vaccinationColors.unvaccinated }, { state: 'Vaccinated', color: vaccinationColors.vaccinated }]",
            "[{ state: 'Unvaccinated', color: vaccinationLegendColors.unvaccinated }, { state: 'Vaccinated', color: vaccinationLegendColors.vaccinated }]",
            1,
        )
        output.write_text(_add_vaccination_chart(document), encoding="utf-8")
        return
    controls_anchor = '    <label>Dot size <input id="dot-size" type="range" min="1" max="24" step="1" value="4"><output id="dot-size-value">4</output></label>'
    if controls_anchor not in document:
        raise RuntimeError("Could not locate the ASSIP viewer controls for the color-mode toggle")
    legend_anchor = '<div id="legend"><div class="legend-title">Disease state</div></div>'
    if legend_anchor not in document:
        raise RuntimeError("Could not locate the ASSIP viewer legend for the color-mode toggle")
    document = document.replace(legend_anchor, '<div id="legend"></div>', 1)
    variables_anchor = "    const dotSizeValue = document.getElementById('dot-size-value');"
    variables = variables_anchor + """
    const diseaseColorsButton = document.getElementById('disease-colors');
    const vaccinationColorsButton = document.getElementById('vaccination-colors');
    const vaccinationColors = { unvaccinated: [17, 24, 39], vaccinated: [168, 85, 247] };
    const vaccinationLegendColors = { unvaccinated: '#111827', vaccinated: '#a855f7' };
    let colorMode = 'disease';
    let currentSimulationTick = 0;
    const vaccinationSeries = seirdSeries.map((row) => {
      const vaccinated = Object.values(vaccinationTicks ?? {}).reduce((count, tick) => count + (Number(tick) <= row[0] ? 1 : 0), 0);
      return [row[0], Math.max(0, Number(vaccinationPopulation) - vaccinated), vaccinated];
    });
"""
    if variables_anchor not in document:
        raise RuntimeError("Could not locate the ASSIP viewer color controls")
    document = document.replace(variables_anchor, variables, 1)
    document = document.replace(
        "          validAgents, pathPoints, maxPathPoints, demographics, dailyRationales } = data;",
        "          validAgents, pathPoints, maxPathPoints, demographics, dailyRationales, vaccinationTicks, vaccinationPopulation } = data;",
        1,
    )
    legend_block = """    legendItems.forEach((item) => {
      const row = document.createElement('div');
      row.className = 'legend-item';
      row.innerHTML = `<span class="legend-swatch" style="background:${item.color}"></span><span>${item.state}</span>`;
      legend.appendChild(row);
    });"""
    replacement = """    function isVaccinated(point) {
      const tick = Number(vaccinationTicks?.[getAgentId(point)]);
      return Number.isFinite(tick) && tick <= currentSimulationTick;
    }

    function agentColor(point) {
      return colorMode === 'vaccination'
        ? (isVaccinated(point) ? vaccinationColors.vaccinated : vaccinationColors.unvaccinated)
        : stateColors[point[2]];
    }

    function updateColorMode() {
      const vaccinationView = colorMode === 'vaccination';
      document.body.classList.toggle('vaccination-view', vaccinationView);
      document.getElementById('color-mode-widget').classList.toggle('vaccination-mode', vaccinationView);
      diseaseColorsButton.classList.toggle('active', !vaccinationView);
      vaccinationColorsButton.classList.toggle('active', vaccinationView);
      diseaseColorsButton.setAttribute('aria-pressed', String(!vaccinationView));
      vaccinationColorsButton.setAttribute('aria-pressed', String(vaccinationView));
      legend.replaceChildren();
      const title = document.createElement('div');
      title.className = 'legend-title';
      title.textContent = vaccinationView ? 'Vaccination state' : 'Disease state';
      legend.appendChild(title);
      const items = vaccinationView
        ? [{ state: 'Unvaccinated', color: vaccinationLegendColors.unvaccinated }, { state: 'Vaccinated', color: vaccinationLegendColors.vaccinated }]
        : legendItems;
      items.forEach((item) => {
        const row = document.createElement('div');
        row.className = 'legend-item';
        row.innerHTML = `<span class="legend-swatch" style="background:${item.color}"></span><span>${item.state}</span>`;
        legend.appendChild(row);
      });
      const currentIndex = Math.min(Math.floor(currentSimulationTick / Math.max(1, seirdSeries.at(-1)?.[0] || 1) * Math.max(0, seirdSeries.length - 1)), Math.max(0, seirdSeries.length - 1));
      drawActiveChart(currentIndex);
    }

    diseaseColorsButton.addEventListener('click', () => { colorMode = 'disease'; updateColorMode(); overlay.setProps({ layers: [makePointLayer(makeAnimatedPoints(performance.now()))] }); });
    vaccinationColorsButton.addEventListener('click', () => { colorMode = 'vaccination'; updateColorMode(); overlay.setProps({ layers: [makePointLayer(makeAnimatedPoints(performance.now()))] }); });
    updateColorMode();"""
    if legend_block not in document:
        raise RuntimeError("Could not locate the ASSIP viewer legend initialization")
    document = document.replace(legend_block, replacement, 1)
    document = document.replace(
        "      currentSimulationMinutes = seirdSeries[index][1];",
        "      currentSimulationMinutes = seirdSeries[index][1];\n      currentSimulationTick = seirdSeries[index][0];",
        1,
    )
    document = document.replace("      getFillColor: d => stateColors[d[2]],", "      getFillColor: d => agentColor(d),", 1)
    document = document.replace("      getLineColor: d => stateColors[d[2]],", "      getLineColor: d => agentColor(d),", 1)
    document = document.replace(
        "        getFillColor: stateColors,\n        getLineColor: stateColors,",
        "        getFillColor: [colorMode, currentSimulationTick],\n        getLineColor: [colorMode, currentSimulationTick],",
        1,
    )
    output.write_text(_add_vaccination_chart(document), encoding="utf-8")


def generate_webgl_visualization(ticks_path: str | Path, road_edges_path: str | Path, output_html: str | Path, *, population_path: str | Path | None = None, seird_path: str | Path | None = None, tick_minutes: int = 5, max_agents: int | None = 1_000, seed: int = 42, vaccination_outlets=None, mua_geojson: str | Path | None = None, county_boundary_json: str | Path | None = None) -> dict[str, Path]:
    """Use ASSIP-26's unmodified path router and WebGL renderer."""
    output = Path(output_html); output.parent.mkdir(parents=True, exist_ok=True)
    path_builder, renderer = _assip_script_modules()
    if not report_status("Normalizing road edges"):
        print("Normalizing Vaxim road edges for the ASSIP router...", flush=True)
    nodes_path, edges_path = _assip_network_files(Path(road_edges_path), output.parent)
    trace_path = Path(ticks_path)
    if population_path is not None and max_agents is not None:
        if not report_status("Selecting representative agents"):
            print(f"Selecting {max_agents:,} representative agents for the animation...", flush=True)
        trace_path = _representative_tick_trace(trace_path, Path(population_path), output.parent, max_agents, seed)
    if not report_status("Loading temporal ABM ticks"):
        print("Loading temporal ABM ticks and full SEIRD series...", flush=True)
    ticks, nodes, series = path_builder.load_temporal_inputs(trace_path, nodes_path, max_agents=None if trace_path != Path(ticks_path) else max_agents, tick_minutes=tick_minutes)
    if seird_path is not None:
        series = load_seird_counts(seird_path)
    paths_path = output.with_name("need_agent_paths_temporal.csv")
    if not report_status("Running batched Dijkstra"):
        print("Routing observed mobility changes on the road network...", flush=True)
    path_builder.generate_temporal_paths(ticks, nodes, edges_path, paths_path, 8, max_agents, 16)
    if not report_status("Writing temporal paths"):
        print("Rendering the original ASSIP-26 WebGL viewer...", flush=True)
    renderer.make_html(paths_path, output, "agent_id", "path", "disease_states", 45.0, max_agents, 30.0, 1, 200, series, None)
    _apply_vaxim_widget_theme(output)
    _add_vaccination_markers(output, vaccination_outlets or ())
    _add_mua_and_county_boundary(output, mua_geojson, county_boundary_json)
    if population_path is not None:
        _apply_vaxim_card_demographics(output, Path(population_path))
    _add_vaccination_color_mode(output, Path(population_path) if population_path is not None else None)
    return {"html": output, "data": output.with_suffix(".json"), "paths": paths_path}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a road-routed WebGL viewer for Vaxim ABM ticks.")
    parser.add_argument("ticks", help="need_agent_ticks.csv")
    parser.add_argument("road_edges", help="Vaxim OSM road-edge CSV")
    parser.add_argument("--output", required=True, help="Output HTML path")
    parser.add_argument("--population", help="Vaxim synthetic population CSV for representative display sampling")
    parser.add_argument("--seird", help="Full-population need_seird_counts.csv written by the ABM")
    parser.add_argument("--tick-minutes", type=int, default=5); parser.add_argument("--max-agents", type=int, default=1_000); parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    for name, path in generate_webgl_visualization(args.ticks, args.road_edges, args.output, population_path=args.population, seird_path=args.seird, tick_minutes=args.tick_minutes, max_agents=args.max_agents, seed=args.seed).items(): print(f"{name}: {path}")


if __name__ == "__main__": main()
