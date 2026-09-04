from __future__ import annotations

import csv
import json
from pathlib import Path

from vaxim.abm import Agent, Building, NeedScheduler, shelter_in_place, vaccinate, zipf_weights
from vaxim.abm.model import assign_candidates
from vaxim.abm.runner import read_agents, run_simulation, write_ticks
from vaxim.abm.visualization import _add_vaccination_markers, generate_webgl_visualization, representative_agent_ids
from vaxim.abm.vaccination import VaccinationBehaviorModel, VaccinationOutlet


def config() -> dict:
    return {
        "seed": 3, "simulation_days": 1, "tick_minutes": 60,
        "effective_speed_kph": 60, "wake_minute_min": 420, "wake_minute_max": 420,
        "bedtime_minute": 1320, "mandatory_start_minute": 480, "mandatory_duration_minutes": 480,
        "candidate_radius_km": 15, "candidate_counts": {"restaurants": 1, "recreation": 1, "errands": 1},
        "zipf_exponent": 1, "need_threshold": 1, "need_rates_per_hour": {"restaurants": 1, "recreation": 0, "errands": 0},
        "dwell_minutes": {"restaurants": 30, "recreation": 30, "errands": 30},
        "stay_home_probability": 0, "flexible_activity_day_probability": 1, "work_attendance_probability": 1,
        "school_participation_probability": 0, "mandatory_return_home_probability": 0, "flexible_return_home_probability": 0,
        "retain_excess_need": True, "infectious_start_rate": 0, "infection_chance": 0,
        "infection_chance_with_vaccine": 0, "reinfection_chance": 0, "reinfection_chance_with_vaccine": 0,
        "exposed_duration_days": [1, 1], "infection_duration_days": [1, 1], "immunity_duration_days": [1, 1],
        "mortality_probabilities": {},
    }


def buildings() -> dict[str, Building]:
    return {
        "home:1": Building("home:1", "home", -122, 47), "work": Building("work", "workplace", -121.99, 47),
        "food": Building("food", "restaurants", -121.995, 47), "fun": Building("fun", "recreation", -121.994, 47),
        "shop": Building("shop", "errands", -121.993, 47),
    }


def test_zipf_and_deterministic_need_schedule():
    assert sum(zipf_weights(3, 1)) == 1
    assert zipf_weights(3, 1)[0] > zipf_weights(3, 1)[1]
    first = Agent(1, "nonworker", "home:1", None, None, 0, {"restaurants": ["food"], "recreation": ["fun"], "errands": ["shop"]})
    second = Agent(1, "nonworker", "home:1", None, None, 0, {"restaurants": ["food"], "recreation": ["fun"], "errands": ["shop"]})
    scheduler = NeedScheduler(buildings(), config(), 3)
    assert scheduler.build_day(first, 0) == scheduler.build_day(second, 0)


def test_candidate_assignment_and_stay_home_need_accumulation():
    settings = {**config(), "stay_home_probability": 1}
    agent = Agent(1, "worker", "home:1", "work", None, 0)
    assign_candidates(agent, buildings(), settings, 3)
    assert "home:1" not in agent.candidates["errands"] and "work" not in agent.candidates["errands"]
    assert NeedScheduler(buildings(), settings, 3).build_day(agent, 0) == []
    assert agent.needs["restaurants"] > 0


def test_decision_placeholders_accept_agent():
    agent = Agent(1, "nonworker", "home:1", None, None, 0)
    assert shelter_in_place(agent) == 0.5
    assert vaccinate(agent) == 0.5


def test_colocated_infection_is_recorded_in_tick_trace(tmp_path: Path):
    settings = {**config(), "infectious_start_rate": 0.5, "infection_chance": 1,
                "exposed_duration_days": [1, 1]}
    shared = {"home": Building("home", "home", -122, 47)}
    agents = [Agent(1, "nonworker", "home", None, None, 0), Agent(2, "nonworker", "home", None, None, 0)]
    output = tmp_path / "ticks.csv"
    write_ticks(output, agents, [], shared, 1, settings)
    with output.open(newline="", encoding="utf-8") as handle:
        states = {row["disease_state"] for row in csv.DictReader(handle)}
    assert "Infectious" in states and "Exposed" in states


def _write_fixture_inputs(tmp_path: Path) -> tuple[Path, Path]:
    population, pois = tmp_path / "population.csv", tmp_path / "pois.csv"
    with population.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["agent_id", "home_id", "home_longitude", "home_latitude", "role", "vaccinated", "age_group", "tract_geoid", "sex", "race_ethnicity"])
        writer.writeheader(); writer.writerows([
            {"agent_id": 1, "home_id": "a", "home_longitude": -122, "home_latitude": 47, "role": "worker", "vaccinated": 0, "age_group": "30-49", "tract_geoid": "1", "sex": "male", "race_ethnicity": "white_non_hispanic"},
            {"agent_id": 2, "home_id": "b", "home_longitude": -122.001, "home_latitude": 47, "role": "student", "vaccinated": 1, "age_group": "18-29", "tract_geoid": "2", "sex": "female", "race_ethnicity": "black_non_hispanic"},
        ])
    with pois.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["poi_id", "category", "longitude", "latitude"])
        writer.writeheader(); writer.writerows([
            {"poi_id": "work", "category": "workplace", "longitude": -121.99, "latitude": 47},
            {"poi_id": "school", "category": "schools", "longitude": -121.98, "latitude": 47},
            {"poi_id": "food", "category": "restaurants", "longitude": -121.995, "latitude": 47},
            {"poi_id": "fun", "category": "recreation", "longitude": -121.994, "latitude": 47},
            {"poi_id": "shop", "category": "errands", "longitude": -121.993, "latitude": 47},
        ])
    return population, pois


def test_vaxim_input_adaptation_and_outputs(tmp_path: Path):
    population, pois = _write_fixture_inputs(tmp_path)
    agents, _ = read_agents(population, pois, config())
    assert agents[0].work_id == "work" and agents[1].school_id == "school"
    paths = run_simulation(population, pois, tmp_path / "output", days=1, trace_agent_count=1, seed=3, calibrate_nhts=False)
    with paths["chains"].open(newline="", encoding="utf-8") as handle:
        chains = list(csv.DictReader(handle))
    with paths["ticks"].open(newline="", encoding="utf-8") as handle:
        ticks = list(csv.DictReader(handle))
    with paths["seird"].open(newline="", encoding="utf-8") as handle:
        seird = list(csv.DictReader(handle))
    assert len(chains) == 2 and all(row["trip_chain"].startswith("[\"home\"") for row in chains)
    assert len(ticks) == 1440 // 60 and all(sum(int(row[field]) for field in ("susceptible", "exposed", "infectious", "recovered", "dead")) == 2 for row in seird)
    assert set(ticks[0]) == {"tick", "agent_id", "disease_state", "lat", "lon", "n_infected", "agents_contacted", "needs", "location_category"}


def test_integrated_tick_run_vaccinates_agents_at_their_scheduled_site(tmp_path: Path):
    population, pois = _write_fixture_inputs(tmp_path)
    model_path = tmp_path / "behavior.json"
    model = VaccinationBehaviorModel(features=["intercept"], coefficients=[100], posterior_std=[0], campaign_horizon_days=1, training_rows=2, observed_rate=1, seed=1)
    model_path.write_text(json.dumps(model.to_dict()), encoding="utf-8")
    paths = run_simulation(population, pois, tmp_path / "integrated", days=1, population_limit=2, trace_agent_count=2, seed=1, calibrate_nhts=False, vaccination_model_path=model_path, vaccination_outlets=[VaccinationOutlet("van", "van", -121.97, 47.0, 10)])
    with paths["vaccination_events"].open(newline="", encoding="utf-8") as handle:
        assert len(list(csv.DictReader(handle))) == 1  # One source-vaccinated fixture agent is excluded.
    with paths["ticks"].open(newline="", encoding="utf-8") as handle:
        assert "vaccinating" in {row["location_category"] for row in csv.DictReader(handle)}


def test_webgl_viewer_routes_ticks_and_writes_scrubbable_payload(tmp_path: Path):
    ticks, edges = tmp_path / "ticks.csv", tmp_path / "roads.csv"
    ticks.write_text(
        "tick,agent_id,disease_state,lat,lon,location_category\n"
        "0,1,Susceptible,47.0,-122.0,home\n1,1,Exposed,47.0,-121.98,restaurants\n"
        "0,2,Infectious,47.0,-122.0,home\n1,2,Infectious,47.0,-121.98,restaurants\n",
        encoding="utf-8",
    )
    with edges.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["from_node_id", "to_node_id", "from_latitude", "from_longitude", "to_latitude", "to_longitude", "length_meters"])
        writer.writeheader(); writer.writerows([
            {"from_node_id": "a", "to_node_id": "b", "from_latitude": 47, "from_longitude": -122, "to_latitude": 47, "to_longitude": -121.99, "length_meters": 750},
            {"from_node_id": "b", "to_node_id": "c", "from_latitude": 47, "from_longitude": -121.99, "to_latitude": 47, "to_longitude": -121.98, "length_meters": 750},
        ])
    paths = generate_webgl_visualization(
        ticks,
        edges,
        tmp_path / "viewer.html",
        tick_minutes=5,
        vaccination_outlets=[VaccinationOutlet("site-1", "Purple marker", -121.98, 47.0, 10)],
    )
    payload = json.loads(paths["data"].read_text(encoding="utf-8"))
    viewer = paths["html"].read_text(encoding="utf-8")
    # The payload is the native ASSIP-26 compact format:
    # [agent id, state ids, activities, road path, simulation ticks].
    agent_one = next(agent for agent in payload["agents"] if agent[0] == "1")
    assert len(agent_one[3]) > 2
    assert payload["seirdSeries"][0][2:] == [1, 0, 1, 0, 0]
    assert "Follow the agent" in viewer and "SEIRD by simulation tick" in viewer
    # The GPU marker canvas is below the controls and the selected-agent card.
    assert "#status,#controls,#legend,#dashboard,#agent-card{position:absolute!important;z-index:10002!important" in viewer
    assert ".maplibregl-popup{z-index:10001!important}" in viewer
    assert ".maplibregl-popup-content{background:#101827!important" in viewer
    assert '"number": 1' in viewer
    assert "Route ${site.number}" in viewer
    assert "marker.getElement().style.zIndex='10000'" in viewer
    _add_vaccination_markers(
        paths["html"], [VaccinationOutlet("site-1", "Purple marker", -121.98, 47.0, 10)]
    )
    assert paths["html"].read_text(encoding="utf-8").count("const vaximVaccinationSites=") == 1


def test_representative_sample_is_seeded_and_stratified(tmp_path: Path):
    population, _ = _write_fixture_inputs(tmp_path)
    first = representative_agent_ids(population, 2, 17)
    assert first == representative_agent_ids(population, 2, 17)
    assert first == {"1", "2"}
