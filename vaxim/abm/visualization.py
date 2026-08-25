"""Road-routed WebGL viewer for :mod:`vaxim.abm` tick output.

The generated HTML uses MapLibre and deck.gl from their public CDNs. Serve its
directory over HTTP (for example ``python -m http.server``) so the browser can
load the adjacent JSON payload.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from vaxim.routing import NoPathError, load_road_graph

from .sampling import representative_agent_ids

STATE_COLORS = {
    "Susceptible": [37, 99, 235], "Exposed": [245, 158, 11],
    "Infectious": [220, 38, 38], "Infected": [220, 38, 38],
    "Recovered": [22, 163, 74], "Dead": [17, 24, 39],
}
STATE_INDEX = {"Susceptible": 0, "Exposed": 1, "Infected": 2, "Infectious": 2, "Recovered": 3, "Dead": 4}


def _progress(label: str, current: int, total: int) -> None:
    total = max(1, total)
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
function drawChart(tick){{const c=document.querySelector('#chart'),x=c.getContext('2d'),s=data.seirdSeries,w=c.width,h=c.height;x.clearRect(0,0,w,h);if(!s.length)return;const max=Math.max(1,...s.flatMap(d=>d.slice(2))),min=s[0][0],end=s.at(-1)[0],cols=['#2563eb','#f59e0b','#dc2626','#16a34a','#111827'];x.font='12px system-ui';x.fillText('SEIRD — click to scrub',6,14);for(let k=0;k<5;k++){{x.strokeStyle=cols[k];x.beginPath();s.forEach((d,i)=>{{const px=20+(d[0]-min)/Math.max(1,end-min)*(w-25),py=h-18-d[k+2]/max*(h-38);i?x.lineTo(px,py):x.moveTo(px,py)}});x.stroke();}}const px=20+(tick-min)/Math.max(1,end-min)*(w-25);x.strokeStyle='#111';x.beginPath();x.moveTo(px,18);x.lineTo(px,h-18);x.stroke();}}
function loop(){{if(playing){{frame=(frame+1)%1001;render();}}requestAnimationFrame(loop);}}
fetch(DATA_URL).then(r=>r.json()).then(d=>{{data=d;document.querySelector('#timeline').max=1000;const selectBox=document.querySelector('#agents');Object.keys(data.agents).sort((a,b)=>Number(a)-Number(b)).forEach(id=>selectBox.add(new Option(`Agent ${{id}}`,id)));document.querySelector('#legend').innerHTML=Object.entries(COLORS).map(([s,c])=>`<span class=legend style=\"background:rgb(${{c}})\"></span>${{s}}`).join('');map=new maplibregl.Map({{container:'map',style:'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json',center:{json.dumps(center)},zoom:12}});map.on('load',()=>{{overlay=new deck.MapboxOverlay({{interleaved:false,layers:[]}});map.addControl(overlay);render();loop();}});document.querySelector('#timeline').oninput=e=>{{frame=+e.target.value;render();}};document.querySelector('#play').onclick=e=>{{playing=!playing;e.target.textContent=playing?'Pause':'Play';}};selectBox.onchange=e=>select(e.target.value);document.querySelector('#follow').onclick=()=>{{followed=followed===selected?null:selected;select(selected);}};document.querySelector('#chart').onclick=e=>{{const r=e.target.getBoundingClientRect();frame=Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*1000);render();}};}});
</script></body></html>"""


def generate_webgl_visualization(ticks_path: str | Path, road_edges_path: str | Path, output_html: str | Path, *, population_path: str | Path | None = None, seird_path: str | Path | None = None, tick_minutes: int = 5, max_agents: int | None = 1_000, seed: int = 42) -> dict[str, Path]:
    """Route ABM movements along roads and write an interactive WebGL viewer."""
    print("Loading ABM tick trace and aggregating SEIRD counts...", flush=True)
    selected = None
    if population_path is not None and max_agents is not None:
        print(f"Selecting a representative {max_agents:,}-agent display sample...", flush=True)
        selected = representative_agent_ids(population_path, max_agents, seed)
    elif max_agents is not None:
        print(f"Using the first {max_agents:,} tick-trace agents; pass --population for representative sampling.", flush=True)
    ticks, series = _load_ticks(Path(ticks_path), max_agents, tick_minutes, selected)
    if seird_path is not None:
        print(f"Loading full-population SEIRD counts: {seird_path}", flush=True)
        series = load_seird_counts(seird_path)
    print(f"Loading road graph: {road_edges_path}", flush=True)
    graph = load_road_graph(road_edges_path)
    print(f"Routing {len(ticks):,} displayed agents along road paths...", flush=True)
    agents = {}
    for index, (agent_id, values) in enumerate(ticks.items(), 1):
        agents[agent_id] = _route_agent_ticks(graph, values)
        _progress("Road routing", index, len(ticks))
    points = [point for agent in agents.values() for point in agent["path"]]
    center = [sum(point[0] for point in points) / len(points), sum(point[1] for point in points) / len(points)]
    tick_values = [value["tick"] for values in ticks.values() for value in values]
    output = Path(output_html); output.parent.mkdir(parents=True, exist_ok=True)
    payload = output.with_suffix(".json")
    print(f"Writing viewer payload: {payload}", flush=True)
    payload.write_text(json.dumps({"agents": agents, "seirdSeries": series, "tickRange": [min(tick_values), max(tick_values)]}, separators=(",", ":")), encoding="utf-8")
    print(f"Writing WebGL viewer: {output}", flush=True)
    output.write_text(_html(payload.name, center), encoding="utf-8")
    print("WebGL viewer generation complete.", flush=True)
    return {"html": output, "data": payload}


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
