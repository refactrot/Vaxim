from __future__ import annotations

from pathlib import Path
import json
import pytest

from vaxim.deployment.demo_cache import reuse_population, reuse_route, reuse_triangle, triangle_cache_key, simulation_cache_key, reuse_simulation, cached_location_matches
from vaxim.deployment.operations import PopulationRequest, TriangleRequest, UptakeRequest
from vaxim.deployment.runtime import AgentContext, ScenarioToolRegistry
from vaxim.deployment.scenario import Artifact, JobRecord, PlacementCandidate, RouteArtifact, Scenario, ScenarioStore


def _scenario() -> Scenario:
    scenario = Scenario()
    scenario.update_request(city="Hinds County", state="MS", outbreak="measles")
    return scenario


def _triangle_request(population: Path, *, k_min: int = 1, k_max: int = 6) -> TriangleRequest:
    return TriangleRequest(
        county="Hinds County", state="MS", trip_legs_csv="", poi_csv="", population_csv=str(population),
        output_dir="output", k_min=k_min, k_max=k_max, depot_policy="fixed_default_depots",
    )


def test_demo_cache_reuses_complete_population_triangle_and_route(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    store = ScenarioStore(tmp_path / "scenarios")
    population, frontier, demand, route_json, route_map = (
        tmp_path / "population.csv", tmp_path / "frontier.csv", tmp_path / "demand.csv",
        tmp_path / "route.json", tmp_path / "route.html",
    )
    population.write_text("agent_id,county,state,home_latitude,home_longitude\n1,Hinds County,MS,32,-90\n", encoding="utf-8")
    frontier.write_text(
        "solution_id,profile_id,site_id,fleet_cap\ntriangle_01,triangle_01,site-a,1\n",
        encoding="utf-8",
    )
    demand.write_text("site_id\nsite-a\n", encoding="utf-8")
    route_json.write_text("{}", encoding="utf-8")
    route_map.write_text("<html></html>", encoding="utf-8")

    source = _scenario()
    source.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population)}))
    request = _triangle_request(population)
    frontier_artifact = source.add_artifact(Artifact(
        kind="frontier_csv", producer="test", paths={"csv": str(frontier)},
        summary={"demo_cache_key": triangle_cache_key(request)},
    ))
    demand_artifact = source.add_artifact(Artifact(kind="site_demand", producer="test", paths={"csv": str(demand)}))
    source.add_candidate(PlacementCandidate(
        id="triangle_01", source="triangle", title="triangle_01", site_ids=["site-a"],
        artifact_id=frontier_artifact.id, demand_artifact_id=demand_artifact.id,
    ))
    route_artifact = source.add_artifact(Artifact(
        kind="route_plan", producer="test", paths={"json": str(route_json), "map": str(route_map)},
    ))
    route = RouteArtifact(candidate_id="triangle_01", artifact_id=route_artifact.id, feasibility="feasible")
    source.routes[route.id] = route
    store.save(source)

    target = _scenario()
    population_artifact = reuse_population(target, store)
    assert population_artifact is not None
    candidates = reuse_triangle(target, store, request)
    assert candidates is not None and [candidate.id for candidate in candidates] == ["triangle_01"]
    assert target.candidates["triangle_01"].demand_artifact_id is not None
    cached_route = reuse_route(target, store, "triangle_01")
    assert cached_route is not None
    assert cached_route.summary["demo_cache"] == "reused from a completed saved scenario"
    assert len(target.routes) == 1


def test_demo_cache_rejects_a_different_fleet_range(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    store = ScenarioStore(tmp_path / "scenarios")
    population, frontier = tmp_path / "population.csv", tmp_path / "frontier.csv"
    population.write_text("agent_id,county,state,home_latitude,home_longitude\n1,Hinds County,MS,32,-90\n", encoding="utf-8")
    frontier.write_text("solution_id,site_id\ntriangle_01,site-a\n", encoding="utf-8")
    source = _scenario()
    source.add_artifact(Artifact(
        kind="frontier_csv", producer="test", paths={"csv": str(frontier)},
        summary={"demo_cache_key": triangle_cache_key(_triangle_request(population, k_min=1, k_max=6))},
    ))
    source.add_candidate(PlacementCandidate(id="triangle_01", source="triangle", title="triangle_01"))
    store.save(source)

    assert reuse_triangle(_scenario(), store, _triangle_request(population, k_min=6, k_max=8)) is None


def test_demo_cache_ignores_missing_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "true")
    store = ScenarioStore(tmp_path / "scenarios")
    source = _scenario()
    source.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(tmp_path / "gone.csv")}))
    store.save(source)

    assert reuse_population(_scenario(), store) is None


def test_population_reuse_needs_data_and_renders_a_new_map(tmp_path, monkeypatch):
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    source = _scenario()
    population = tmp_path / "population.csv"
    population.write_text("agent_id,county,state,home_latitude,home_longitude\n1,Hinds County,MS,32,-90\n", encoding="utf-8")
    old_map = tmp_path / "old.html"
    source.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population), "map": str(old_map)}))
    store = ScenarioStore(tmp_path / "scenarios")
    store.save(source)
    target = _scenario()
    reused = reuse_population(target, store)
    assert reused is not None and reused.paths["csv"] == str(population)
    assert Path(reused.paths["map"]).is_file() and reused.paths["map"] != str(old_map)
    assert Path(reused.paths["points"]).is_file()
    for path in (store.directory / ".artifact_cache").glob("*.json"):
        cached = json.loads(path.read_text(encoding="utf-8"))
        assert all("map" not in a["paths"] for a in cached["artifacts"].values() if a["kind"] == "synthetic_population")


def test_demo_cache_rejects_custom_population_size_and_wrong_scope(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    csv = tmp_path / "population.csv"
    csv.write_text("agent_id,county,state,home_latitude,home_longitude\n1,Hinds County,MS,32,-90\n", encoding="utf-8")
    store = ScenarioStore(tmp_path / "scenarios")
    source = _scenario()
    source.add_artifact(Artifact(
        kind="synthetic_population", producer="test", paths={"csv": str(csv)},
        summary={"county": "Hinds County", "state": "MS", "population_size": 1000},
    ))
    store.save(source)
    assert reuse_population(_scenario(), store) is None

    source.add_artifact(Artifact(
        kind="synthetic_population", producer="test", paths={"csv": str(csv)},
        summary={"county": "Riverside County", "state": "CA"},
    ))
    store.save(source)
    assert reuse_population(_scenario(), store) is None


def test_registry_skips_population_job_when_demo_cache_is_available(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "on")
    population = tmp_path / "population.csv"
    population.write_text("agent_id,county,state,home_latitude,home_longitude\n1,Hinds County,MS,32,-90\n", encoding="utf-8")
    store = ScenarioStore(tmp_path / "scenarios")
    source = _scenario()
    source.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population)}))
    store.save(source)
    target = Scenario()
    target.update_request(city="Hinds County", state="MS")
    target.add_artifact(Artifact(
        kind="study_validation", producer="test",
        summary={"location": {"name": "Hinds County, MS", "valid": True}, "disease": {"disease": ""}},
    ))

    result = ScenarioToolRegistry().prepare_population(AgentContext(
        scenario=target, store=store, operations=object(), jobs=object(), user_message="",
        authorizations={"prepare_population"},
    ))

    assert result.next_state["demo_cache"] is True
    assert not target.jobs


def test_demo_cache_reuses_population_in_active_scenario(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    population = tmp_path / "population.csv"
    population.write_text("agent_id,county,state,home_latitude,home_longitude\n1,Hinds County,MS,32,-90\n", encoding="utf-8")
    store = ScenarioStore(tmp_path / "scenarios")
    scenario = _scenario()
    saved = scenario.add_artifact(Artifact(
        kind="synthetic_population", producer="DataAgent", paths={"csv": str(population)},
    ))
    scenario.add_artifact(Artifact(
        kind="study_validation", producer="test",
        summary={"location": {"name": "Hinds County, MS", "valid": True},
                 "disease": {"disease": "measles", "has_vaccine": True}},
    ))

    result = ScenarioToolRegistry().prepare_population(AgentContext(
        scenario=scenario, store=store, operations=object(), jobs=object(), user_message="",
        authorizations={"prepare_population"},
    ))

    assert result.artifact_ids == [saved.id]
    assert result.next_state["source"] == "the current scenario"
    assert len([a for a in scenario.artifacts.values() if a.kind == "synthetic_population"]) == 1


def test_demo_cache_does_not_override_explicit_population_size(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    population = tmp_path / "population.csv"
    population.write_text("agent_id,county,state,home_latitude,home_longitude\n1,Hinds County,MS,32,-90\n", encoding="utf-8")
    store = ScenarioStore(tmp_path / "scenarios")
    scenario = _scenario()
    scenario.add_artifact(Artifact(kind="synthetic_population", producer="DataAgent", paths={"csv": str(population)}))
    scenario.add_artifact(Artifact(
        kind="study_validation", producer="test",
        summary={"location": {"name": "Hinds County, MS", "valid": True},
                 "disease": {"disease": "measles", "has_vaccine": True}},
    ))

    class Operations:
        def queue_population(self, current: Scenario, request: PopulationRequest) -> JobRecord:
            assert request.population_size == 1000
            return current.add_job(JobRecord(kind="generate_population"))

    result = ScenarioToolRegistry().prepare_population(AgentContext(
        scenario=scenario, store=store, operations=Operations(), jobs=object(), user_message="",
        authorizations={"prepare_population"},
    ), PopulationRequest(population_size=1000))

    assert len(result.job_ids) == 1
    assert result.next_state.get("demo_cache") is None


def _simulation_fixture(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    store = ScenarioStore(tmp_path / "scenarios")
    population, model, pois, route_path, output = [tmp_path / name for name in
                                                 ("population.csv", "model.json", "pois.csv", "route.json", "output.json")]
    for path in (population, model, pois, output):
        path.write_text("{}", encoding="utf-8")
    route_path.write_text(json.dumps({"start_date": "2026-10-31", "trips": [
        {"date": "2026-10-31", "stops": [{"stop_id": "stop:site-a", "doses_delivered": 20}]},
    ]}), encoding="utf-8")
    source = _scenario()
    source.add_candidate(PlacementCandidate(id="triangle_05", source="triangle", title="Triangle 5", site_ids=["site-a"]))
    source.select_candidate("triangle_05")
    source.add_artifact(Artifact(kind="weekly_mobility", producer="test", paths={"poi_csv": str(pois)}))
    route_artifact = source.add_artifact(Artifact(kind="route_plan", producer="test", paths={"json": str(route_path)},
                                                summary={"fleet": 2, "horizon_days": 30}))
    route = RouteArtifact(candidate_id="triangle_05", artifact_id=route_artifact.id, feasibility="partial")
    source.routes[route.id] = route
    request = UptakeRequest(population_csv=str(population), behavior_model_path=str(model),
                            outlets=[dict(outlet_id="site-a", kind="van", longitude=-90, latitude=32, daily_capacity=1000)],
                            days=30, output_dir=str(tmp_path / "simulation"))
    artifact = source.add_artifact(Artifact(kind=kind, producer="test", paths={"summary": str(output)},
                                          summary={"candidate_id": "triangle_05", "demo_cache_key": simulation_cache_key(source, request, kind)}))
    store.save(source)
    target = source.model_copy(deep=True)
    target.scenario_id = "target"
    target.artifacts.pop(artifact.id)
    return source, target, store, request, output


@pytest.mark.parametrize("kind", ["uptake_simulation", "infection_comparison"])
def test_reuses_serialized_simulation_without_starting_a_job(tmp_path, monkeypatch, kind):
    source, target, store, request, output = _simulation_fixture(tmp_path, monkeypatch, kind)
    reused = reuse_simulation(target, store, request, kind)
    assert reused and reused.producer == "DemoCache"
    assert reused.paths["summary"] == str(output)
    assert not target.jobs
    assert bool(target.simulations) == (kind == "uptake_simulation")
    assert reuse_simulation(target, store, request, kind).id == reused.id


def test_output_cache_survives_chat_deletion_without_caching_ai_messages(tmp_path, monkeypatch):
    source, target, store, request, output = _simulation_fixture(tmp_path, monkeypatch, "uptake_simulation")
    source.append_history("master", "This generated AI response must not enter the artifact cache.")
    store.save(source)
    (store.directory / f"{source.scenario_id}.json").unlink()
    snapshots = list((store.directory / ".artifact_cache").glob("*.json"))
    assert snapshots
    for path in snapshots:
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["history"] == [] and payload["jobs"] == {} and payload["autonomous_runs"] == {}
        assert "This generated AI response" not in path.read_text(encoding="utf-8")
    assert not list(store.directory.glob("*.json"))
    assert reuse_simulation(target, store, request, "uptake_simulation") is not None


@pytest.mark.parametrize("change", ["days", "model", "population", "capacity", "seeds", "route", "scope", "missing", "empty", "disabled"])
def test_simulation_cache_rejects_incompatible_or_incomplete_outputs(tmp_path, monkeypatch, change):
    source, target, store, request, output = _simulation_fixture(tmp_path, monkeypatch, "uptake_simulation")
    if change == "days":
        request.days = 31
    elif change in {"model", "population"}:
        Path(request.behavior_model_path if change == "model" else request.population_csv).write_text("changed", encoding="utf-8")
    elif change == "capacity":
        request.outlets[0]["daily_capacity"] = 500
    elif change == "seeds":
        request.seeds = list(range(10, 20))
    elif change == "route":
        route = next(iter(target.routes.values()))
        route_path = Path(target.artifacts[route.artifact_id].paths["json"])
        route_path.write_text(route_path.read_text().replace('"doses_delivered": 20', '"doses_delivered": 15'))
    elif change == "scope":
        target.request.geography_scope = "city"
    elif change == "missing":
        output.unlink()
    elif change == "empty":
        output.write_text("")
    else:
        monkeypatch.setenv("VAXIM_DEMO_CACHE", "0")
    assert reuse_simulation(target, store, request, "uptake_simulation") is None


def test_cached_location_matches_preserve_namesakes_in_multiple_states(tmp_path, monkeypatch):
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    store = ScenarioStore(tmp_path)
    for city, state in [("Riverside", "CA"), ("Riverside County", "CA"), ("Riverside", "IL")]:
        scenario = Scenario()
        scenario.update_request(city=city, state=state)
        store.save(scenario)
    assert cached_location_matches("create a plan for riverside?", tmp_path) == [
        {"city": "Riverside", "state": "CA"}, {"city": "Riverside", "state": "IL"},
    ]
    assert cached_location_matches("create a plan for Cook County", tmp_path) == []


def test_demo_quota_waits_share_one_deadline(monkeypatch):
    from urllib.error import HTTPError
    from vaxim.deployment import gemini
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    current = [100.0]
    sleeps = []
    monkeypatch.setattr(gemini.time, "monotonic", lambda: current[0])
    def sleep(seconds):
        sleeps.append(seconds)
        current[0] += seconds
    monkeypatch.setattr(gemini.time, "sleep", sleep)
    calls = []
    def provider(*_args):
        calls.append(True)
        if len(calls) < 3:
            raise HTTPError("https://provider.test", 429, "quota", {"Retry-After": "2"}, None)
        return "live result"
    llm = gemini.GeminiLLM.__new__(gemini.GeminiLLM)
    monkeypatch.setattr(llm, "_groq_text", provider)
    token = gemini._CHAT_DEADLINE.set(106.0)
    try:
        assert llm._quota_aware_groq_text("request") == "live result"
        assert sleeps == [2.0, 2.0]
        assert gemini._llm_timeout_seconds() == 2.0
    finally:
        gemini._CHAT_DEADLINE.reset(token)


def test_demo_quota_does_not_wait_past_deadline(monkeypatch):
    from urllib.error import HTTPError
    from vaxim.deployment import gemini
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")
    monkeypatch.setattr(gemini.time, "monotonic", lambda: 100.0)
    def provider(*_args):
        raise HTTPError("https://provider.test", 429, "quota", {"Retry-After": "30"}, None)
    llm = gemini.GeminiLLM.__new__(gemini.GeminiLLM)
    monkeypatch.setattr(llm, "_groq_text", provider)
    token = gemini._CHAT_DEADLINE.set(122.0)
    try:
        with pytest.raises(HTTPError):
            llm._quota_aware_groq_text("request")
    finally:
        gemini._CHAT_DEADLINE.reset(token)
