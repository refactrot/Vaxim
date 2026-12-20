"""Basemaps and initial views shared by new and saved map presentations."""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

OSM_TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
OSM_ATTRIBUTION = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>'
BASEMAP_VERSION = "vaxim-osm-basemap:v2"
STUDY_VIEW_VERSION = "vaxim-study-view:v1"


def focus_leaflet_study_area(document: str) -> str:
    """Start candidate and route/van-animation maps at their study boundary.

    Healthcare inventories and road paths can extend beyond the selected city.
    Fit the boundary already embedded in these maps, keeping those layers
    available when the user pans or zooms out.
    """
    if (STUDY_VIEW_VERSION in document or "L.map(" not in document
            or not any(control in document for control in ('id="triangle"', 'id="animation-mode"'))):
        return document
    before, closing, after = document.rpartition("</script>")
    if not closing:
        return document
    script = """
/* __VERSION__ */
if(data.boundary){
    const studyBounds=L.geoJSON(data.boundary).getBounds();
    if(studyBounds.isValid())map.fitBounds(studyBounds,{padding:[24,24],maxZoom:13,animate:false});
}
""".replace("__VERSION__", STUDY_VIEW_VERSION)
    return before + script + closing + after


def local_leaflet_basemap(document: str, road_csv: str | Path | None = None) -> str:
    """Use OSM alone, removing legacy embedded street-network backgrounds.

    Keep the historical function signature for existing renderer callers. The
    road CSV is deliberately never read or embedded in the presentation.
    """
    if BASEMAP_VERSION in document or "L.map(" not in document:
        return document
    script = ("/* " + BASEMAP_VERSION + " */L.tileLayer(" + json.dumps(OSM_TILE_URL)
              + ",{maxZoom:19,referrerPolicy:'strict-origin-when-cross-origin',attribution:"
              + json.dumps(OSM_ATTRIBUTION) + "}).addTo(map);")
    legacy = r"\(\(\)=>\{\s*(?:/\* vaxim-osm-basemap:v1 \*/\s*)?const cached=.*?\n\}\)\(\);"
    if re.search(legacy, document, re.S):
        return re.sub(legacy, lambda _match: script, document, count=1, flags=re.S)
    return re.sub(r"L\.tileLayer\(['\"]https://(?:\{s\}\.)?tile\.openstreetmap\.org/.*?\.addTo\(map\);",
                  lambda _match: script, document, count=1, flags=re.S)


def osm_maplibre_style() -> dict:
    return {"version": 8, "sources": {"osm": {
        "type": "raster", "tiles": [OSM_TILE_URL], "tileSize": 256,
        "maxzoom": 19, "attribution": OSM_ATTRIBUTION,
    }}, "layers": [{"id": "background", "type": "background", "paint": {"background-color": "#eef0e9"}},
                   {"id": "osm", "type": "raster", "source": "osm"}]}


def osm_maplibre_basemap(document: str, road_csv: str | Path | None = None) -> str:
    """Replace only the style; preserve cached agents, paths and controls."""
    if BASEMAP_VERSION in document or "new maplibregl.Map(" not in document:
        return document
    constructor = document.index("new maplibregl.Map(")
    match = re.search(r"\bstyle\s*:\s*", document[constructor:])
    if not match:
        return document
    start = constructor + match.end()
    # Supported saved styles: object, quoted URL, or our old fallback IIFE.
    quote, depth, escaped = None, 0, False
    for end in range(start, len(document)):
        char = document[end]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
                if depth == 0:
                    break
        elif char in "\"'":
            quote = char
        elif char in "{[(":
            depth += 1
        elif char in "}])":
            depth -= 1
            if depth == 0:
                if document[end + 1:end + 3] == "()":
                    end += 2
                break
        elif depth == 0:
            return document
    else:
        return document
    style = "/* " + BASEMAP_VERSION + " */" + json.dumps(osm_maplibre_style(), separators=(",", ":"))
    return document[:start] + style + document[end + 1:]


@lru_cache(maxsize=256)
def _refresh_saved_map(path: str, size: int, modified: int) -> bool:
    target = Path(path)
    document = target.read_text(encoding="utf-8")
    updated = focus_leaflet_study_area(osm_maplibre_basemap(local_leaflet_basemap(document)))
    if updated == document:
        return False
    target.write_text(updated, encoding="utf-8")
    return True


def refresh_saved_map(path: str | Path, road_csv: str | Path | None = None) -> bool:
    """Upgrade saved presentation once per file version, without recomputation."""
    target = Path(path)
    if not target.is_file() or target.suffix.lower() != ".html":
        return False
    stat = target.stat()
    return _refresh_saved_map(str(target.resolve()), stat.st_size, stat.st_mtime_ns)
