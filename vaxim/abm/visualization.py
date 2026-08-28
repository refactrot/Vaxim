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
import sys
import types
from contextlib import contextmanager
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
    replacement = """[['Vaccine', 0], ['Sex', 1], ['Race', 2], ['Age bracket', 3], [\"Bachelor's\", 4], ['Income', 5], ['Health insured', 6]]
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
#status,#controls,#legend,#dashboard,#agent-card{background:#0a1725e8!important;color:#e9f2ff!important;border:1px solid #ffffff20!important;border-radius:10px!important;box-shadow:0 8px 30px #0008!important;backdrop-filter:blur(8px)}
#status,#controls,#legend,#dashboard,#agent-card,button,input,select{font-family:system-ui,sans-serif!important}
button{background:#a855f7!important;color:#e9f2ff!important;border:1px solid #ffffff20!important;border-radius:6px!important}
button:hover{background:#a855f7!important;filter:brightness(1.12)}button:disabled{opacity:.5;cursor:not-allowed}
select{background:#18334b!important;color:#e9f2ff!important;border:1px solid #ffffff20!important;border-radius:6px!important}
input[type=range]{accent-color:#a855f7}#progress{color:#a9bed2!important}.legend-title{color:#e9f2ff}.legend-item{color:#cbd9e7}.legend-swatch{border-color:#ffffff55!important}
#agent-card .close{color:#e9f2ff!important}#agent-card dt,#agent-card .muted{color:#a9bed2!important}#agent-card dd{color:#e9f2ff!important}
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
function drawChart(tick){{const c=document.querySelector('#chart'),x=c.getContext('2d'),s=data.seirdSeries,w=c.width,h=c.height;x.clearRect(0,0,w,h);if(!s.length)return;const max=Math.max(1,...s.flatMap(d=>d.slice(2))),min=s[0][0],end=s.at(-1)[0],cols=['#2563eb','#f59e0b','#dc2626','#16a34a','#111827'];x.font='12px system-ui';x.fillText('SEIRD — click to scrub',6,14);for(let k=0;k<5;k++){{x.strokeStyle=cols[k];x.beginPath();s.forEach((d,i)=>{{const px=20+(d[0]-min)/Math.max(1,end-min)*(w-25),py=h-18-d[k+2]/max*(h-38);i?x.lineTo(px,py):x.moveTo(px,py)}});x.stroke();}}const px=20+(tick-min)/Math.max(1,end-min)*(w-25);x.strokeStyle='#111';x.beginPath();x.moveTo(px,18);x.lineTo(px,h-18);x.stroke();}}
function loop(){{if(playing){{frame=(frame+1)%1001;render();}}requestAnimationFrame(loop);}}
fetch(DATA_URL).then(r=>r.json()).then(d=>{{data=d;document.querySelector('#timeline').max=1000;const selectBox=document.querySelector('#agents');Object.keys(data.agents).sort((a,b)=>Number(a)-Number(b)).forEach(id=>selectBox.add(new Option(`Agent ${{id}}`,id)));document.querySelector('#legend').innerHTML=Object.entries(COLORS).map(([s,c])=>`<span class=legend style=\"background:rgb(${{c}})\"></span>${{s}}`).join('');map=new maplibregl.Map({{container:'map',style:'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json',center:{json.dumps(center)},zoom:12}});map.on('load',()=>{{overlay=new deck.MapboxOverlay({{interleaved:false,layers:[]}});map.addControl(overlay);render();loop();}});document.querySelector('#timeline').oninput=e=>{{frame=+e.target.value;render();}};document.querySelector('#play').onclick=e=>{{playing=!playing;e.target.textContent=playing?'Pause':'Play';}};selectBox.onchange=e=>select(e.target.value);document.querySelector('#follow').onclick=()=>{{followed=followed===selected?null:selected;select(selected);}};document.querySelector('#chart').onclick=e=>{{const r=e.target.getBoundingClientRect();frame=Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*1000);render();}};}});
</script></body></html>"""


def generate_webgl_visualization(ticks_path: str | Path, road_edges_path: str | Path, output_html: str | Path, *, population_path: str | Path | None = None, seird_path: str | Path | None = None, tick_minutes: int = 5, max_agents: int | None = 1_000, seed: int = 42) -> dict[str, Path]:
    """Use ASSIP-26's unmodified path router and WebGL renderer."""
    output = Path(output_html); output.parent.mkdir(parents=True, exist_ok=True)
    path_builder, renderer = _assip_script_modules()
    print("Normalizing Vaxim road edges for the ASSIP router...", flush=True)
    nodes_path, edges_path = _assip_network_files(Path(road_edges_path), output.parent)
    trace_path = Path(ticks_path)
    if population_path is not None and max_agents is not None:
        print(f"Selecting {max_agents:,} representative agents for the animation...", flush=True)
        trace_path = _representative_tick_trace(trace_path, Path(population_path), output.parent, max_agents, seed)
    print("Loading temporal ABM ticks and full SEIRD series...", flush=True)
    ticks, nodes, series = path_builder.load_temporal_inputs(trace_path, nodes_path, max_agents=None if trace_path != Path(ticks_path) else max_agents, tick_minutes=tick_minutes)
    if seird_path is not None:
        series = load_seird_counts(seird_path)
    paths_path = output.with_name("need_agent_paths_temporal.csv")
    print("Routing observed mobility changes on the road network...", flush=True)
    path_builder.generate_temporal_paths(ticks, nodes, edges_path, paths_path, 8, max_agents, 16)
    print("Rendering the original ASSIP-26 WebGL viewer...", flush=True)
    renderer.make_html(paths_path, output, "agent_id", "path", "disease_states", 45.0, max_agents, 30.0, 1, 200, series, None)
    _apply_vaxim_widget_theme(output)
    if population_path is not None:
        _apply_vaxim_card_demographics(output, Path(population_path))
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
