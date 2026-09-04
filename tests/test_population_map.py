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
