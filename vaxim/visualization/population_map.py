"""Render every synthetic person as a point in a self-contained WebGL map."""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import sys
import re
import os
import hashlib
from functools import lru_cache
from uuid import uuid4
from array import array
from pathlib import Path
from typing import Iterable, Mapping, Sequence


ROLE_INDEX = {
    "worker": 0,
    "student": 1,
    "student_worker": 2,
    "unemployed": 3,
    "homemaker": 4,
    "retired": 5,
    "not_in_labor_force": 6,
}
ROLE_LABELS = [*ROLE_INDEX, "other"]
DEFAULT_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
POINT_DATA_FORMAT = "vaxim.population-points/v1"


def _point_data_path(source: Path) -> Path:
    return source.parent / ".map_data" / f"{source.stem}.points.json"


def _population_fingerprint(source: Path) -> dict:
    stat = source.stat()
    return {"bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}


def population_view_signature(source: str | Path, study_name: str | None = None) -> str:
    source = Path(source)
    root = source.parent / "web" / "osm"
    key = source.stem.removesuffix("_synthetic_population")
    inputs = [_population_fingerprint(source), study_name, os.getenv("VAXIM_MAP_TILE_URL", DEFAULT_TILE_URL)]
    for name in (f"{key}_boundary.json",):
        path = root / name
        inputs.append(_population_fingerprint(path) if path.is_file() else None)
    return hashlib.sha256((_HTML_TEMPLATE + json.dumps(inputs, sort_keys=True)).encode()).hexdigest()


@lru_cache(maxsize=8)
def _read_point_cache(path: str, modified: int, size: int) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cached_point_data(source: Path) -> dict | None:
    path = _point_data_path(source)
    try:
        stat = path.stat()
        data = _read_point_cache(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
        if data["format"] != POINT_DATA_FORMAT or data["population"] != _population_fingerprint(source):
            return None
        metadata = data["metadata"]
        people = int(metadata["people"])
        for key, count in (("points", people * 12), ("ids", people * 4),
                           ("attributes", people * int(metadata["attributeStride"]))):
            if len(data[key]) != 4 * ((count + 2) // 3):
                return None
        return data if people > 0 else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _mercator(longitude: float, latitude: float) -> tuple[float, float]:
    latitude = min(85.05112878, max(-85.05112878, latitude))
    x = (longitude + 180.0) / 360.0
    radians = math.radians(latitude)
    y = (1.0 - math.asinh(math.tan(radians)) / math.pi) / 2.0
    return x, y


def _geometry_rings(geometry: Mapping[str, object]) -> list[list[Sequence[float]]]:
    coordinates = geometry.get("coordinates")
    if not isinstance(coordinates, list):
        return []
    if geometry.get("type") == "Polygon":
        return [ring for ring in coordinates if isinstance(ring, list)]
    if geometry.get("type") == "MultiPolygon":
        return [
            ring
            for polygon in coordinates
            if isinstance(polygon, list)
            for ring in polygon
            if isinstance(ring, list)
        ]
    return []


def _load_boundary(path: Path | None) -> list[list[list[float]]]:
    if path is None or not path.is_file():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    candidates: Iterable[object]
    if isinstance(payload, list):
        candidates = payload
    else:
        candidates = [payload]
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        geometry = candidate.get("geojson", candidate)
        if not isinstance(geometry, dict):
            continue
        rings = []
        for ring in _geometry_rings(geometry):
            projected = []
            for point in ring:
                if isinstance(point, list) and len(point) >= 2:
                    x, y = _mercator(float(point[0]), float(point[1]))
                    projected.append([x, y])
            if projected:
                rings.append(projected)
        if rings:
            return rings
    return []


def _default_boundary(input_path: Path, city: str, state: str) -> Path | None:
    safe_name = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in f"{city}_{state}".strip()
    ).strip("_")
    population_key = input_path.stem.removesuffix("_synthetic_population").removesuffix(
        "_population"
    )
    candidates = [
        # The generator and downloader use this key, whereas CSV rows may hold
        # a presentation name such as "Apache County".
        input_path.parent / "web" / "osm" / f"{population_key}_boundary.json",
        input_path.parent / "osm" / f"{population_key}_boundary.json",
        input_path.parent / "web" / "osm" / f"{safe_name}_boundary.json",
        input_path.parent / "osm" / f"{safe_name}_boundary.json",
    ]
    return next((candidate for candidate in candidates if candidate.is_file()), None)


def _little_endian_bytes(values: array) -> bytes:
    if sys.byteorder == "little":
        return values.tobytes()
    copy = array(values.typecode, values)
    copy.byteswap()
    return copy.tobytes()


def _encoded_array(values: array) -> str:
    return base64.b64encode(_little_endian_bytes(values)).decode("ascii")


def render_population_map(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    boundary_path: str | Path | None = None,
    study_name: str | None = None,
    tile_url: str | None = None,
) -> Path:
    """Read a synthetic-population CSV and write a standalone WebGL HTML map."""

    source = Path(input_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    destination = (
        Path(output_path)
        if output_path is not None
        else source.with_name(f"{source.stem}_map.html")
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    cached = _cached_point_data(source)
    if cached is not None:
        return _write_population_view(source, destination, cached, boundary_path, study_name, tile_url)

    vertices = array("f")
    agent_ids = array("I")
    attributes = array("B")
    attribute_names = (
        "sex", "race_ethnicity", "age_group", "education", "household_income", "home_source"
    )
    categories: dict[str, list[str]] = {name: [] for name in attribute_names}
    category_index: dict[str, dict[str, int]] = {name: {} for name in attribute_names}
    role_counts = [0] * len(ROLE_LABELS)
    min_x = min_y = math.inf
    max_x = max_y = -math.inf
    county = state = ""
    row_count = 0
    missing_coordinates = 0
    unique_homes: set[tuple[str, str]] = set()

    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        latitude_field = "home_latitude" if "home_latitude" in fields else "lat"
        longitude_field = "home_longitude" if "home_longitude" in fields else "lon"
        missing_fields = {
            field
            for field in (latitude_field, longitude_field)
            if field not in fields
        }
        if missing_fields:
            raise ValueError(
                "Population CSV lacks home coordinates. Regenerate it with the "
                "current SyntheticPopulationGenerator (missing: "
                + ", ".join(sorted(missing_fields))
                + ")."
            )
        for row in reader:
            row_count += 1
            county = county or str(row.get("county") or row.get("city", ""))
            state = state or str(row.get("state", ""))
            try:
                latitude = float(row[latitude_field])
                longitude = float(row[longitude_field])
            except (TypeError, ValueError):
                missing_coordinates += 1
                continue
            if not (
                math.isfinite(latitude)
                and math.isfinite(longitude)
                and -90 <= latitude <= 90
                and -180 <= longitude <= 180
            ):
                missing_coordinates += 1
                continue
            x, y = _mercator(longitude, latitude)
            role_index = ROLE_INDEX.get(str(row.get("role", "")), len(ROLE_LABELS) - 1)
            vertices.extend((x, y, float(role_index)))
            agent_ids.append(int(row.get("agent_id") or row_count))
            for name in attribute_names:
                value = str(row.get(name, "") or "unknown")
                index = category_index[name].setdefault(value, len(categories[name]))
                if index == len(categories[name]):
                    categories[name].append(value)
                attributes.append(index)
            attributes.append(1 if str(row.get("health_insured", "")).strip().casefold() in {"1", "true", "yes"} else 0)
            attributes.append(1 if str(row.get("vaccinated", "")).strip().casefold() in {"1", "true", "yes"} else 0)
            unique_homes.add((row.get(latitude_field, ""), row.get(longitude_field, "")))
            role_counts[role_index] += 1
            min_x, max_x = min(min_x, x), max(max_x, x)
            min_y, max_y = min(min_y, y), max(max_y, y)

    if row_count == 0:
        raise ValueError("Population CSV contains no people")
    if missing_coordinates:
        raise ValueError(
            f"{missing_coordinates:,} of {row_count:,} people lack valid home "
            "coordinates; refusing to produce a map that omits people."
        )

    metadata = {
        "county": county, "state": state,
        "people": row_count,
        "renderedPeople": row_count,
        "sampled": False,
        "uniqueHomes": len(unique_homes),
        "bounds": [min_x, min_y, max_x, max_y],
        "roles": ROLE_LABELS,
        "roleCounts": role_counts,
        "attributeNames": attribute_names,
        "attributeCategories": categories,
        "attributeStride": len(attribute_names) + 2,
    }
    data = {"format": POINT_DATA_FORMAT, "population": _population_fingerprint(source), "metadata": metadata,
            "points": _encoded_array(vertices), "ids": _encoded_array(agent_ids), "attributes": _encoded_array(attributes)}
    cache_path = _point_data_path(source)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(f".{uuid4().hex}.tmp")
    temporary.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    temporary.replace(cache_path)
    return _write_population_view(source, destination, data, boundary_path, study_name, tile_url)


def _write_population_view(source: Path, destination: Path, data: dict, boundary_path, study_name, tile_url) -> Path:
    metadata = dict(data["metadata"])
    county, state = metadata.pop("county"), metadata.pop("state")
    resolved_boundary = Path(boundary_path) if boundary_path else _default_boundary(source, county, state)
    metadata["boundary"] = _load_boundary(resolved_boundary)
    metadata["title"] = f"{study_name or county}, {state} synthetic population".strip(", ") or source.stem
    metadata["tileUrl"] = os.getenv("VAXIM_MAP_TILE_URL", DEFAULT_TILE_URL) if tile_url is None else tile_url
    html = _population_document(metadata, data["points"], data["ids"], data["attributes"])
    destination.write_text(html, encoding="utf-8")
    return destination


def _population_document(metadata: dict, points: str, ids: str, attributes: str) -> str:
    html = _HTML_TEMPLATE.replace("__METADATA__", json.dumps(metadata, separators=(",", ":")).replace("</", "<\\/"))
    return (html.replace("__POINT_DATA__", points).replace("__AGENT_IDS__", ids)
            .replace("__AGENT_ATTRIBUTES__", attributes))


def refresh_population_basemap(map_path: str | Path, road_csv: str | Path | None) -> bool:
    """Update presentation of a saved population map without rebuilding agents."""
    path = Path(map_path)
    page = path.read_text(encoding="utf-8")
    match = re.search(r'const meta=(\{.*?\});const encoded="([^"]*)",encodedIds="([^"]*)",encodedAttributes="([^"]*)";', page, re.S)
    if match is None:
        return False
    metadata = json.loads(match[1])
    metadata["tileUrl"] = os.getenv("VAXIM_MAP_TILE_URL", DEFAULT_TILE_URL)
    metadata.pop("localRoads", None)
    path.write_text(_population_document(metadata, match[2], match[3], match[4]), encoding="utf-8")
    return True


_HTML_TEMPLATE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vaxim population map</title>
<style>
:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}
*{box-sizing:border-box}body{margin:0;overflow:hidden}#map,#points{position:fixed;inset:0;width:100%;height:100%}
#map{background:#d9d6ce}#points{cursor:grab}#points:active{cursor:grabbing}
.panel{position:fixed;z-index:3;background:#0a1725e8;border:1px solid #ffffff20;border-radius:10px;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px)}
#info{left:16px;top:16px;max-width:390px;padding:14px 16px}h1{font-size:17px;margin:0 0 4px}.sub{color:#a9bed2;margin-bottom:10px}
#legend{display:grid;grid-template-columns:auto 1fr auto;gap:5px 8px}.swatch{width:10px;height:10px;border-radius:50%;align-self:center}.count{color:#9db2c8;font-variant-numeric:tabular-nums}
#controls{left:16px;bottom:62px;padding:12px;width:220px}label{display:grid;grid-template-columns:1fr 52px;gap:6px;margin:7px 0;color:#cbd9e7}input{grid-column:1/-1;width:100%}input[type=range]{accent-color:#a855f7}input[type=range]::-webkit-slider-thumb{background:#a855f7}input[type=range]::-webkit-slider-runnable-track{accent-color:#a855f7}input[type=range]::-moz-range-thumb{background:#a855f7;border-color:#d8b4fe}input[type=range]::-moz-range-progress{background:#a855f7}
#coords{left:16px;bottom:16px;padding:7px 10px;color:#a9bed2;font-variant-numeric:tabular-nums}.hint{margin-top:9px;color:#7f96aa;font-size:12px}
#attribution{position:fixed;z-index:3;right:5px;bottom:4px;padding:2px 5px;background:#fffd;color:#253443;font-size:11px}#attribution a{color:#245b82}
#basemap{grid-column:1/-1;width:100%;padding:7px 9px;background:#18334b;border:1px solid #ffffff25;border-radius:6px;color:#e9f2ff;font:inherit}#basemapStatus{font-size:11px;color:#9db2c8;margin-top:7px}
button{background:#18334b;color:#e9f2ff;border:1px solid #ffffff20;border-radius:6px;padding:5px 9px;cursor:pointer}
#agent{left:16px;top:16px;z-index:5;width:430px;max-width:calc(100vw - 32px);padding:14px 16px;background:#fffffff7;color:#293544;border:1px solid #c8d1dc;box-shadow:0 8px 30px #0005}.hidden{display:none}.agent-title{font-size:18px;font-weight:700;margin:0 26px 10px 0}.close{position:absolute;right:12px;top:8px;background:transparent;border:0;color:#3f4d5d;font-size:25px;padding:0 4px}.agent-grid{display:grid;grid-template-columns:1fr auto;gap:5px 20px;font-size:16px}.agent-grid dt{color:#5a6b7d}.agent-grid dd{margin:0;font-weight:700;text-align:right}.agent-note{margin-top:10px;color:#697887;font-size:12px}
</style>
</head>
<body>
<canvas id="map"></canvas><canvas id="points"></canvas>
<section id="info" class="panel"><h1 id="title"></h1><div class="sub" id="summary"></div><div id="legend"></div><div class="hint">Drag to pan · wheel to zoom · click a person for details · double-click to reset</div></section>
<section id="controls" class="panel"><label>Point size <span id="sizeValue">2.0</span><input id="size" type="range" min="1" max="30" step="0.5" value="2"></label><label>Opacity <span id="alphaValue">1.00</span><input id="alpha" type="range" min="0.01" max="1" step="0.01" value="1.00"></label><label for="basemap">Background</label><select id="basemap"><option value="osm">Street map</option><option value="detailed">Terrain map</option></select><button id="reset">Reset view</button><div id="basemapStatus" aria-live="polite"></div></section>
<aside id="agent" class="panel hidden" aria-live="polite"><button class="close" id="closeAgent" aria-label="Close">×</button><h2 class="agent-title">Synthetic agent</h2><dl class="agent-grid" id="agentInfo"></dl><div class="agent-note">All fields describe a synthetic individual. Home coordinates are the stored synthetic-home location.</div></aside>
<div id="coords" class="panel">WebGL population layer</div>
<div id="attribution"></div>
<script>
const meta=__METADATA__;const encoded="__POINT_DATA__",encodedIds="__AGENT_IDS__",encodedAttributes="__AGENT_ATTRIBUTES__";
const colors=[[0.22,0.72,1],[0.98,0.72,0.2],[0.54,0.43,1],[1,0.38,0.4],[0.2,0.85,0.57],[0.72,0.62,0.95],[0.55,0.67,0.75],[0.9,0.9,0.9]];
document.title=meta.title;document.querySelector('#title').textContent=meta.title;document.querySelector('#summary').textContent=`${meta.people.toLocaleString()} people · all synthetic agents · ${meta.uniqueHomes.toLocaleString()} unique home locations`;
const legend=document.querySelector('#legend');meta.roles.forEach((role,i)=>{const c=colors[i].map(v=>Math.round(v*255));legend.insertAdjacentHTML('beforeend',`<i class="swatch" style="background:rgb(${c})"></i><span>${role.replaceAll('_',' ')}</span><span class="count">${meta.roleCounts[i].toLocaleString()}</span>`)});
function decode(encoded){const raw=atob(encoded),bytes=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);return bytes.buffer}const data=new Float32Array(decode(encoded)),agentIds=new Uint32Array(decode(encodedIds)),attributes=new Uint8Array(decode(encodedAttributes));
const canvas=document.querySelector('#points'),map=document.querySelector('#map'),ctx=map.getContext('2d'),sizeInput=document.querySelector('#size'),alphaInput=document.querySelector('#alpha'),coords=document.querySelector('#coords'),resetButton=document.querySelector('#reset'),agentPanel=document.querySelector('#agent'),agentInfo=document.querySelector('#agentInfo');const gl=canvas.getContext('webgl',{antialias:true,alpha:true});if(!gl)throw Error('WebGL is unavailable in this browser');
const vs=`attribute vec2 a_position;attribute float a_role;uniform vec2 u_center;uniform vec2 u_viewport;uniform float u_scale;uniform float u_size;varying float v_role;void main(){vec2 d=a_position-u_center;gl_Position=vec4(d.x*u_scale*2.0/u_viewport.x,-d.y*u_scale*2.0/u_viewport.y,0,1);gl_PointSize=u_size;v_role=a_role;}`;
const fs=`precision mediump float;varying float v_role;uniform float u_alpha;vec3 color(float r){if(r<.5)return vec3(.22,.72,1.);if(r<1.5)return vec3(.98,.72,.2);if(r<2.5)return vec3(.54,.43,1.);if(r<3.5)return vec3(1.,.38,.4);if(r<4.5)return vec3(.2,.85,.57);if(r<5.5)return vec3(.72,.62,.95);if(r<6.5)return vec3(.55,.67,.75);return vec3(.9);}void main(){vec2 p=gl_PointCoord-.5;if(dot(p,p)>.25)discard;gl_FragColor=vec4(color(v_role),u_alpha);}`;
function shader(type,source){const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s}const program=gl.createProgram();gl.attachShader(program,shader(gl.VERTEX_SHADER,vs));gl.attachShader(program,shader(gl.FRAGMENT_SHADER,fs));gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);const stride=12,pos=gl.getAttribLocation(program,'a_position'),role=gl.getAttribLocation(program,'a_role');gl.enableVertexAttribArray(pos);gl.vertexAttribPointer(pos,2,gl.FLOAT,false,stride,0);gl.enableVertexAttribArray(role);gl.vertexAttribPointer(role,1,gl.FLOAT,false,stride,8);
const uniforms={center:gl.getUniformLocation(program,'u_center'),viewport:gl.getUniformLocation(program,'u_viewport'),scale:gl.getUniformLocation(program,'u_scale'),size:gl.getUniformLocation(program,'u_size'),alpha:gl.getUniformLocation(program,'u_alpha')};
const tileCache=new Map();let center=[0,0],scale=1,initialScale=1,drag=null;const b=meta.bounds;
const osmCredit='© <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap contributors</a>',providers={detailed:{url:'https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}',label:'Terrain map',credit:'<a href="https://www.usgs.gov/programs/national-geospatial-program/national-map" target="_blank" rel="noopener">USGS The National Map</a>'},osm:{url:'https://tile.openstreetmap.org/{z}/{x}/{y}.png',label:'Street map',credit:osmCredit}};
const basemapSelect=document.querySelector('#basemap'),basemapStatus=document.querySelector('#basemapStatus');let initialMap=!meta.tileUrl?'osm':meta.tileUrl===providers.osm.url?'osm':meta.tileUrl===providers.detailed.url?'detailed':'custom';if(initialMap==='custom'){providers.custom={url:meta.tileUrl,label:'Configured map',credit:osmCredit};basemapSelect.add(new Option('Configured map','custom'))}let provider=providers[initialMap];basemapSelect.value=initialMap;
function mapCredit(){document.querySelector('#attribution').innerHTML=provider.credit+(provider.credit!==osmCredit?' · '+osmCredit:'')}
mapCredit();basemapSelect.onchange=()=>{for(const tile of tileCache.values())tile.image?.close?.();tileCache.clear();provider=providers[basemapSelect.value];mapCredit();draw()};
let backgroundPending=false;function scheduleBackground(){if(backgroundPending)return;backgroundPending=true;requestAnimationFrame(()=>{backgroundPending=false;background()})}
function reset(){center=[(b[0]+b[2])/2,(b[1]+b[3])/2];scale=Math.min(innerWidth/Math.max(b[2]-b[0],1e-9),innerHeight/Math.max(b[3]-b[1],1e-9))*.9;initialScale=scale;draw()}
function resize(){const dpr=Math.min(devicePixelRatio||1,2);for(const c of [canvas,map]){c.width=Math.round(innerWidth*dpr);c.height=Math.round(innerHeight*dpr);c.style.width=innerWidth+'px';c.style.height=innerHeight+'px'}gl.viewport(0,0,canvas.width,canvas.height);reset()}
function screen(p){return [(p[0]-center[0])*scale+innerWidth/2,(p[1]-center[1])*scale+innerHeight/2]}
function getTile(z,x,y){const n=2**z,wrapped=((x%n)+n)%n,url=provider.url.replace('{z}',z).replace('{x}',wrapped).replace('{y}',y),key=url;if(tileCache.has(key))return tileCache.get(key);const item={image:null,ready:false,failed:false};tileCache.set(key,item);fetch(url,{referrerPolicy:'strict-origin-when-cross-origin',signal:AbortSignal.timeout(6000)}).then(response=>{if(!response.ok)throw Error('Map background unavailable');return response.blob()}).then(blob=>createImageBitmap(blob)).then(bitmap=>{if(tileCache.get(key)!==item){bitmap.close();return}item.image=bitmap;item.ready=true;scheduleBackground()}).catch(()=>{item.failed=true;scheduleBackground()});if(tileCache.size>256){const oldest=tileCache.keys().next().value;tileCache.get(oldest).image?.close?.();tileCache.delete(oldest)}return item}
function background(){ctx.clearRect(0,0,map.width,map.height);const dpr=map.width/innerWidth;ctx.save();ctx.scale(dpr,dpr);ctx.fillStyle='#d9d6ce';ctx.fillRect(0,0,innerWidth,innerHeight);const z=Math.max(0,Math.min(19,Math.round(Math.log2(scale/256)))),n=2**z,tileWorld=1/n,left=center[0]-innerWidth/(2*scale),right=center[0]+innerWidth/(2*scale),top=center[1]-innerHeight/(2*scale),bottom=center[1]+innerHeight/(2*scale),x0=Math.floor(left/tileWorld),x1=Math.floor(right/tileWorld),y0=Math.max(0,Math.floor(top/tileWorld)),y1=Math.min(n-1,Math.floor(bottom/tileWorld));if(provider.url)for(let x=x0;x<=x1;x++)for(let y=y0;y<=y1;y++){const tile=getTile(z,x,y),q=screen([x*tileWorld,y*tileWorld]),tileSize=tileWorld*scale;if(tile.ready)ctx.drawImage(tile.image,q[0],q[1],tileSize+1,tileSize+1)}const loaded=[...tileCache.values()].some(tile=>tile.ready),failed=[...tileCache.values()].some(tile=>tile.failed);basemapStatus.textContent=loaded?provider.label:failed?'Map background unavailable':'Loading '+provider.label.toLowerCase()+'…';const outline=()=>{for(const ring of meta.boundary){ctx.beginPath();ring.forEach((p,i)=>{const q=screen(p);i?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.stroke()}};ctx.lineJoin='round';ctx.lineCap='round';ctx.strokeStyle='rgba(255,255,255,.88)';ctx.lineWidth=6;outline();ctx.strokeStyle='#000';ctx.lineWidth=3;outline();ctx.restore()}
function draw(){background();gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);const dpr=canvas.width/innerWidth;gl.uniform2f(uniforms.center,...center);gl.uniform2f(uniforms.viewport,canvas.width,canvas.height);gl.uniform1f(uniforms.scale,scale*dpr);gl.uniform1f(uniforms.size,+sizeInput.value*dpr);gl.uniform1f(uniforms.alpha,+alphaInput.value);gl.drawArrays(gl.POINTS,0,meta.people)}
function unmercator(x,y){return [Math.atan(Math.sinh(Math.PI*(1-2*y)))*180/Math.PI,x*360-180]}
function details(index){const base=index*meta.attributeStride,roleName=meta.roles[Math.round(data[index*3+2])].replaceAll('_',' '),entry=(label,value)=>`<dt>${label}</dt><dd>${value}</dd>`,value=name=>meta.attributeCategories[name][attributes[base+meta.attributeNames.indexOf(name)]]||'unknown',[lat,lon]=unmercator(data[index*3],data[index*3+1]),healthIndex=base+meta.attributeNames.length,vaccineIndex=healthIndex+1;agentInfo.innerHTML=entry('Agent',agentIds[index])+entry('Activity',roleName)+entry('Home Lat',lat.toFixed(8))+entry('Home Lon',lon.toFixed(8))+entry('Home source',value('home_source').replaceAll('_',' '))+entry('Vaccine',attributes[vaccineIndex]?'Yes':'No')+entry('Sex',value('sex'))+entry('Race',value('race_ethnicity'))+entry('Age bracket',value('age_group'))+entry("Bachelor's",value('education')==='bachelors_or_higher'?'Yes':'No')+entry('Income',value('household_income').replaceAll('_',' '))+entry('Health insured',attributes[healthIndex]?'Yes':'No');agentPanel.classList.remove('hidden')}
function pick(clientX,clientY){const x=center[0]+(clientX-innerWidth/2)/scale,y=center[1]+(clientY-innerHeight/2)/scale,threshold=Math.max(8,+sizeInput.value*.75)/scale,limit=threshold*threshold;let closest=-1,best=limit;for(let i=0;i<meta.people;i++){const dx=data[i*3]-x,dy=data[i*3+1]-y,d=dx*dx+dy*dy;if(d<best){best=d;closest=i}}if(closest>=0)details(closest)}
let moved=false;canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY,...center];moved=false;canvas.setPointerCapture(e.pointerId)});canvas.addEventListener('pointermove',e=>{if(drag){if(Math.abs(e.clientX-drag[0])+Math.abs(e.clientY-drag[1])>4)moved=true;center=[drag[2]-(e.clientX-drag[0])/scale,drag[3]-(e.clientY-drag[1])/scale];draw()}const x=center[0]+(e.clientX-innerWidth/2)/scale,y=center[1]+(e.clientY-innerHeight/2)/scale;const lon=x*360-180,lat=Math.atan(Math.sinh(Math.PI*(1-2*y)))*180/Math.PI;coords.textContent=`${lat.toFixed(5)}, ${lon.toFixed(5)} · ${(scale/initialScale).toFixed(1)}×`});canvas.addEventListener('pointerup',e=>{if(!moved)pick(e.clientX,e.clientY);drag=null});canvas.addEventListener('wheel',e=>{e.preventDefault();const before=[center[0]+(e.clientX-innerWidth/2)/scale,center[1]+(e.clientY-innerHeight/2)/scale];scale*=Math.exp(-e.deltaY*.0015);center=[before[0]-(e.clientX-innerWidth/2)/scale,before[1]-(e.clientY-innerHeight/2)/scale];draw()},{passive:false});canvas.addEventListener('dblclick',reset);document.querySelector('#closeAgent').onclick=()=>agentPanel.classList.add('hidden');resetButton.onclick=reset;for(const input of [sizeInput,alphaInput])input.oninput=()=>{document.querySelector('#'+input.id+'Value').textContent=(+input.value).toFixed(input.id==='size'?1:2);draw()};addEventListener('resize',resize);resize();
</script>
</body></html>'''


def _cli() -> None:
    parser = argparse.ArgumentParser(
        description="Render every synthetic person in a standalone WebGL HTML map."
    )
    parser.add_argument("population_csv", help="population CSV with home coordinates")
    parser.add_argument("--output", help="output HTML path")
    parser.add_argument("--boundary", help="optional OSM/Nominatim boundary JSON")
    parser.add_argument(
        "--tile-url",
        default=DEFAULT_TILE_URL,
        help="raster tile URL template containing {z}, {x}, and {y}",
    )
    args = parser.parse_args()
    output = render_population_map(
        args.population_csv,
        args.output,
        boundary_path=args.boundary,
        tile_url=args.tile_url,
    )
    print(output)


if __name__ == "__main__":
    _cli()
