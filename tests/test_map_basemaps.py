from vaxim.visualization.basemaps import (
    BASEMAP_VERSION,
    OSM_TILE_URL,
    local_leaflet_basemap,
    osm_maplibre_basemap,
    refresh_saved_map,
)


def test_legacy_local_background_upgrades_without_changing_cached_layers(tmp_path):
    roads = tmp_path / "roads.csv"
    # An unreadable road payload must have no effect on OSM-only rendering.
    roads.write_bytes(b"\xff\xff")
    legacy = "const map=L.map('map');(()=>{\nconst cached={segments:'abc'};\nnew StreetLayer().addTo(map);\n})();renderCachedRoutes();"
    upgraded = local_leaflet_basemap(legacy, None)
    assert OSM_TILE_URL in upgraded
    assert "cached" not in upgraded and "StreetLayer" not in upgraded
    assert upgraded.endswith(".addTo(map);renderCachedRoutes();")
    assert local_leaflet_basemap(upgraded, roads) == upgraded


def test_maplibre_replaces_only_style_and_keeps_agent_payload():
    for style in ("'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json'",
                  "{version:8,sources:{osm:{tiles:['old/{z}/{x}/{y}']}},layers:[]}",
                  "(()=>{/* vaxim-osm-basemap:v1 */const cached={};return {version:8,sources:{},layers:[]}})()"):
        page = "const agents=[{id:42,path:[[1,2],[3,4]]}];new maplibregl.Map({container:'map',style:" + style + ",center:[1,2],zoom:12});renderAgents(agents);"
        upgraded = osm_maplibre_basemap(page)
        assert OSM_TILE_URL in upgraded and "cartocdn" not in upgraded
        assert '"type":"background"' in upgraded and "cached-streets" not in upgraded
        assert upgraded.startswith("const agents=[{id:42,path:[[1,2],[3,4]]}];")
        assert upgraded.endswith(",center:[1,2],zoom:12});renderAgents(agents);")
        assert osm_maplibre_basemap(upgraded) == upgraded


def test_saved_map_upgrade_does_not_touch_simulation_data(tmp_path):
    page = tmp_path / "integrated_animation.html"
    page.write_text("new maplibregl.Map({style:{version:8,sources:{},layers:[]},zoom:12});")
    data = tmp_path / "integrated_animation_data.js"
    data.write_bytes(b"window.__needWebglData={agents:[42]};")
    before = data.read_bytes()
    assert refresh_saved_map(page)
    assert not refresh_saved_map(page)
    assert data.read_bytes() == before


def test_population_and_reports_are_not_replaced_by_leaflet_migration():
    page = "<html>const cached={};const people=316017;</html>"
    assert local_leaflet_basemap(page, None) == page
    assert osm_maplibre_basemap(page, None) == page
