import csv
import json

from vaxim.visualization.population_map import render_population_map


def test_population_map_renders_all_agents_with_clickable_agent_details(tmp_path):
    population = tmp_path / "Hinds_County_MS_synthetic_population.csv"
    with population.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "agent_id",
                "county",
                "state",
                "home_latitude",
                "home_longitude",
                "role",
                "sex",
                "race_ethnicity",
                "age_group",
                "education",
                "household_income",
                "health_insured",
                "vaccinated",
            ],
        )
        writer.writeheader()
        writer.writerows(
            [
                {
                    "agent_id": "41",
                    "county": "Hinds County",
                    "state": "MS",
                    "home_latitude": "32.2988",
                    "home_longitude": "-90.1848",
                    "role": "worker",
                    "sex": "female",
                    "race_ethnicity": "Black",
                    "age_group": "30-49",
                    "education": "bachelors_or_higher",
                    "household_income": "50000_74999",
                    "health_insured": "True",
                    "vaccinated": "False",
                },
                {
                    "agent_id": "42",
                    "county": "Hinds County",
                    "state": "MS",
                    "home_latitude": "32.2990",
                    "home_longitude": "-90.1850",
                    "role": "student",
                    "sex": "male",
                    "race_ethnicity": "White",
                    "age_group": "18-29",
                    "education": "no_bachelors",
                    "household_income": "under_50000",
                    "health_insured": "False",
                    "vaccinated": "True",
                },
            ]
        )

    output = render_population_map(population)
    page = output.read_text(encoding="utf-8")

    assert '"title":"Hinds County, MS synthetic population"' in page
    assert '"people":2' in page
    assert '"renderedPeople":2' in page
    assert '"sampled":false' in page
    assert 'id="size" type="range" min="1" max="30" step="0.5" value="2"' in page
    assert 'id="alpha" type="range" min="0.01" max="1" step="0.01" value="1.00"' in page
    assert 'id="agentInfo"' in page
    assert "click a person for details" in page
    assert "gl.drawArrays(gl.POINTS,0,meta.people)" in page
    assert "Susceptible" not in page


def test_population_map_uses_population_filename_key_for_boundary(tmp_path):
    population = tmp_path / "Apache_AZ_synthetic_population.csv"
    population.write_text(
        "agent_id,county,state,home_latitude,home_longitude,role\n"
        "1,Apache County,AZ,35.4,-109.5,worker\n",
        encoding="utf-8",
    )
    boundary_dir = tmp_path / "web" / "osm"
    boundary_dir.mkdir(parents=True)
    (boundary_dir / "Apache_AZ_boundary.json").write_text(
        json.dumps([{"geojson": {"type": "Polygon", "coordinates": [
            [[-109.7, 35.3], [-109.3, 35.3], [-109.3, 35.6], [-109.7, 35.3]]
        ]}}]),
        encoding="utf-8",
    )

    page = render_population_map(population).read_text(encoding="utf-8")

    assert '"boundary":[[[' in page
    assert "ctx.strokeStyle='#000'" in page
    assert "ctx.lineWidth=3" in page


def test_refresh_removes_legacy_street_network_without_changing_agents(tmp_path):
    from vaxim.visualization.population_map import refresh_population_basemap
    population = tmp_path / "Town_CA_synthetic_population.csv"
    population.write_text("agent_id,county,state,home_latitude,home_longitude,role\n1,Town,CA,34,-117,worker\n", encoding="utf-8")
    roads = tmp_path / "web/osm/Town_CA_road_edges.csv"
    roads.parent.mkdir(parents=True)
    roads.write_text("from_longitude,from_latitude,to_longitude,to_latitude,highway,name,length_meters\n"
                     "-117,34,-117.01,34.01,primary,Main Street,100\n"
                     "-117.01,34.01,-117,34,primary,Main Street,100\n", encoding="utf-8")
    output = render_population_map(population, tile_url="")
    before = output.read_text(encoding="utf-8")
    assert '"tileUrl":""' in before
    assert "localRoads" not in before and "drawCachedRoads" not in before
    assert refresh_population_basemap(output, roads)
    after = output.read_text(encoding="utf-8")
    assert '"tileUrl":"https://tile.openstreetmap.org/{z}/{x}/{y}.png"' in after
    assert "localRoads" not in after and "drawCachedRoads" not in after
    import re
    pattern = r'const encoded="([^"]*)",encodedIds="([^"]*)",encodedAttributes="([^"]*)"'
    assert re.search(pattern, before).groups() == re.search(pattern, after).groups()


def test_leaflet_uses_osm_and_keeps_overlay_code(tmp_path):
    from vaxim.visualization.basemaps import local_leaflet_basemap
    page = "const map=L.map('map');L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{attribution:'&copy; OpenStreetMap contributors'}).addTo(map);renderSites();"
    repaired = local_leaflet_basemap(page, None)
    assert "https://tile.openstreetmap.org/{z}/{x}/{y}.png" in repaired
    assert "vaxim-local-streets" not in repaired
    assert repaired.endswith("renderSites();")


def test_new_map_template_uses_cached_points_without_reading_population_again(tmp_path, monkeypatch):
    from pathlib import Path
    from vaxim.visualization import population_map as module
    population = tmp_path / "Town_CA_synthetic_population.csv"
    population.write_text("agent_id,county,state,home_latitude,home_longitude,role\n1,Town,CA,34,-117,worker\n", encoding="utf-8")
    first = render_population_map(population, tmp_path / "first.html")
    cache = module._point_data_path(population)
    saved_data = cache.read_bytes()
    payload = json.loads(saved_data)
    assert "tileUrl" not in payload["metadata"] and "title" not in payload["metadata"]
    assert "<html" not in cache.read_text(encoding="utf-8")
    first.unlink()
    original_open = Path.open
    def without_csv_read(self, *args, **kwargs):
        if self == population:
            raise AssertionError("The cached population coordinates should be reused.")
        return original_open(self, *args, **kwargs)
    monkeypatch.setattr(Path, "open", without_csv_read)
    monkeypatch.setattr(module, "_HTML_TEMPLATE", module._HTML_TEMPLATE.replace("<title>Vaxim population map</title>", "<title>Updated map design</title>"))
    fresh = render_population_map(population, tmp_path / "fresh.html", study_name="Town city")
    assert "Updated map design" in fresh.read_text(encoding="utf-8")
    assert '"title":"Town city, CA synthetic population"' in fresh.read_text(encoding="utf-8")
    assert cache.read_bytes() == saved_data


def test_point_cache_is_invalidated_when_population_changes(tmp_path):
    population = tmp_path / "Town_CA_synthetic_population.csv"
    header = "agent_id,county,state,home_latitude,home_longitude,role\n"
    population.write_text(header + "1,Town,CA,34,-117,worker\n", encoding="utf-8")
    render_population_map(population)
    population.write_text(header + "1,Town,CA,34,-117,worker\n2,Town,CA,34.1,-117.1,retired\n", encoding="utf-8")
    assert '"people":2' in render_population_map(population).read_text(encoding="utf-8")
