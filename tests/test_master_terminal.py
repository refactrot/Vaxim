from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def disable_user_demo_cache(monkeypatch):
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "0")

from vaxim.deployment.agents import DispatchDecision, MasterAgent, TurnIntent, ValidationAgent, _fallback_intake
from vaxim.deployment.candidates import import_frontier_csv
from vaxim.deployment.jobs import ManagedJobRunner
from vaxim.deployment.scenario import Artifact, JobRecord, PlacementCandidate, Scenario, ScenarioStore
from vaxim.deployment.terminal import MasterTerminal


@pytest.fixture(autouse=True)
def fixture_geography(monkeypatch):
    # Dispatch tests use known fixture counties; geocoder/cache behavior is
    # tested independently in test_deployment_validation.py.
    monkeypatch.setattr(
        "vaxim.deployment.validation._us_place_exists",
        lambda place, state: (place.casefold(), state.upper()) in {
            ("hinds county", "MS"), ("seattle county", "WA"),
        },
    )


def _frontier(path: Path) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["solution_id", "budget", "radius_km", "mobile_van_count", "solver_status", "site_id"])
        writer.writeheader()
        writer.writerows([
            {"solution_id": "k1", "budget": 1, "radius_km": 3, "mobile_van_count": 1, "solver_status": "OPTIMAL", "site_id": "site-a"},
            {"solution_id": "k2", "budget": 2, "radius_km": 2, "mobile_van_count": 2, "solver_status": "OPTIMAL", "site_id": "site-b"},
        ])
    return path


def test_candidate_selection_is_explicit_and_master_is_neutral(tmp_path: Path) -> None:
    store = ScenarioStore(tmp_path / "scenarios")
    terminal = MasterTerminal(store, use_llm=False)
    terminal.execute('/new city="Seattle County" state=WA outbreak=measles')
    scenario = terminal.scenario
    assert scenario is not None
    assert scenario.request.city == "Seattle County"
    scenario.add_artifact(Artifact(
        kind="study_validation", producer="test",
        summary={"location": {"name": "Seattle County, WA", "valid": True}, "disease": {"disease": "measles"}},
    ))
    import_frontier_csv(scenario, _frontier(tmp_path / "frontier.csv"), source="routine")
    store.save(scenario)

    text = terminal.execute("which candidate is best?")
    assert scenario.selected_candidate_id is None
    assert "will not choose" in text
    assert "k1" in terminal.execute("/show candidates")
    assert terminal.execute("/select k2").startswith("Selected candidate: k2")
    assert scenario.selected_candidate_id == "k2"


def test_master_routes_only_relevant_agents_and_never_starts_route(tmp_path: Path) -> None:
    scenario = Scenario()
    results = MasterAgent().dispatch("show candidate frontier", scenario)
    assert any("Candidate planning" in result.summary for result in results)
    assert all("Routing agent" not in result.summary for result in results)
    assert scenario.selected_candidate_id is None


def test_first_natural_message_creates_a_scenario_and_records_stated_facts(tmp_path: Path) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    response = terminal.execute("im investigating measles in hinds county missisipi. can you help me create a vaccination plan?")
    assert terminal.scenario is not None
    assert terminal.scenario.request.city == "Hinds County"
    assert terminal.scenario.request.state == "MS"
    assert terminal.scenario.request.outbreak == "measles"
    assert "Hinds County, MS" in response
    assert "ABM simulation was not started" not in response


def test_empty_model_decision_does_not_trigger_keyword_intake_or_abm() -> None:
    class OvereagerDispatcher:
        def structured(self, _prompt: str, schema: type):
            if schema is DispatchDecision:
                return schema(agents=["research", "data", "optimize", "abm"])
            return schema()

    scenario = Scenario()
    results = MasterAgent(llm=OvereagerDispatcher()).dispatch(
        "im investigating measles in hinds county missisipi. can you help me create a vaccination plan?",
        scenario,
    )
    response = MasterAgent.compose(results)
    assert "ABM simulation was not started" not in response
    assert scenario.request.state is None


def test_capability_questions_use_the_llm_without_authorizing_work(tmp_path: Path) -> None:
    class ConversationalLLM:
        def __init__(self) -> None:
            self.text_prompts: list[str] = []

        def structured(self, _prompt: str, schema: type):
            return schema()

        def text(self, prompt: str) -> str:
            self.text_prompts.append(prompt)
            return "I heard you."

    llm = ConversationalLLM()
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), master=MasterAgent(llm=llm))
    assert terminal.execute("googoogaga") == "I heard you."
    response = terminal.execute("Hello! What can you do?")
    assert response == "I heard you."
    assert len(llm.text_prompts) == 2


def test_disease_optional_policy_is_given_to_the_llm_for_candidate_questions(tmp_path: Path) -> None:
    class PolicyLLM:
        def __init__(self) -> None:
            self.prompt = ""

        def structured(self, _prompt: str, schema: type):
            return schema()

        def text(self, prompt: str) -> str:
            self.prompt = prompt
            return "A disease is not required; please provide the county and state."

    llm = PolicyLLM()
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), master=MasterAgent(llm=llm))

    response = terminal.execute("is it possible to make a plan without a disease? i just want to see candidates for a county")

    assert response == "A disease is not required; please provide the county and state."
    assert "county and state" in response
    assert "A disease is optional for population generation" in llm.prompt


def test_validation_agent_blocks_non_vaccine_hiv_plan_and_persists_provenance() -> None:
    class Checker:
        def validate_location(self, city: str, state: str) -> bool:
            return (city, state) == ("Hinds County", "MS")

        def vaccine_fact(self, disease: str):
            return {"disease": disease, "infectious": True, "has_vaccine": False, "source": "https://example.test/hiv"}

    scenario = Scenario()
    scenario.request = scenario.request.model_validate({"city": "Hinds County", "state": "MS", "outbreak": "hiv"})
    result = ValidationAgent(checker=Checker()).handle("maybe hiv", scenario)
    assert "no preventive vaccine" in result.summary
    assert result.blockers
    assert scenario.artifacts[result.artifact_ids[0]].kind == "study_validation"


def test_county_and_state_abbreviation_are_sufficient_for_intake() -> None:
    facts = _fallback_intake("yo get me a synth pop on hinds county ms pls. wanna create a vax plan for hiv")
    assert facts.city == "Hinds County"
    assert facts.state == "MS"
    assert facts.outbreak == "hiv"


@pytest.mark.parametrize("message", [
    "create a vax plan for riverside, ca",
    "create a vax plan for Riverside CA",
    "Riverside, CA",
    "Riverside, California",
    "the city of Riverside, CA",
    "the city of Riverside, California",
    "create a vax plan for La Ca\u00f1ada Flintridge, CA",
])
def test_plan_location_intake_preserves_city_and_state(message: str) -> None:
    facts = _fallback_intake(message)
    expected_city = "La Ca\u00f1ada Flintridge" if "Flintridge" in message else "Riverside"
    assert (facts.city, facts.state) == (expected_city, "CA")


def test_plan_location_intake_preserves_accented_county() -> None:
    facts = _fallback_intake("create a vax plan for Do\u00f1a Ana County, NM")
    assert (facts.city, facts.state) == ("Do\u00f1a Ana County", "NM")


def test_county_and_misspelled_full_state_are_sufficient_for_population_intake() -> None:
    facts = _fallback_intake("get me a synth pop on hinds county misipie stat")
    assert facts.city == "Hinds County"
    assert facts.state == "MS"
    assert facts.outbreak is None


def test_master_uses_structured_llm_intake_before_persisting_scenario() -> None:
    class IntakeLLM:
        def structured(self, _prompt: str, schema: type):
            assert schema is not DispatchDecision
            return schema(city="Hinds County", state="Mississippi")

    scenario = Scenario()
    MasterAgent(llm=IntakeLLM()).dispatch("please make a population for Hinds County, Mississippi", scenario)
    assert scenario.request.city == "Hinds County"
    assert scenario.request.state == "MS"


def test_fragmented_county_and_misspelled_state_are_persistable_intake_facts() -> None:
    """A location fragment must populate durable state before the reply is written."""

    facts = _fallback_intake("right now. hinds county misipispi")
    assert facts.city == "Hinds County"
    assert facts.state == "MS"


def test_active_job_blocks_natural_language_and_can_be_cancelled(tmp_path: Path) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute("/new")
    assert terminal.scenario is not None
    job = terminal.scenario.add_job(JobRecord(kind="generate_population"))
    job.set_status("running", message="Downloading source data")
    blocked = terminal.execute("yuppers")
    assert "not accepting new requests" in blocked
    assert terminal.execute(f"/cancel {job.id}").startswith("Cancelled")
    assert job.status == "cancelled"


def test_explicit_population_request_retries_after_a_failed_population_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed build is history, not permission to ignore a new user request."""

    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS')
    assert terminal.scenario is not None
    terminal.scenario.add_artifact(Artifact(
        kind="study_validation", producer="test",
        summary={"location": {"name": "Hinds County, MS", "valid": True}},
    ))
    failed = terminal.scenario.add_job(JobRecord(kind="build_synthetic_population"))
    failed.set_status("failed", message="Overpass timed out")

    queued: list[tuple[str, str]] = []
    replacement = JobRecord(kind="build_synthetic_population")
    monkeypatch.setattr(
        terminal.operations,
        "queue_data_preparation",
        lambda _scenario, *, county, state: (queued.append((county, state)) or replacement),
    )

    response = terminal.execute("get me a synthetic population for Hinds County, MS")

    assert queued == [("Hinds County", "MS")]
    assert "Hang tight" in response


def test_population_completion_asks_for_plan_intent_not_a_selection(tmp_path: Path) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS')
    assert terminal.scenario is not None
    population = terminal.scenario.add_artifact(Artifact(
        kind="synthetic_population", producer="DataAgent",
        paths={"csv": str(tmp_path / "population.csv"), "map": str(tmp_path / "population_map.html")},
    ))
    job = terminal.scenario.add_job(JobRecord(kind="build_synthetic_population", artifact_ids=[population.id]))
    job.set_status("succeeded", message="Generated the synthetic population and opened its map.")

    handoff = terminal._job_completion(job)

    assert "candidate" not in handoff.casefold()
    assert "mobile vaccination locations" in handoff
    assert "depots/sites" in handoff
    assert "broad coverage" in handoff
    assert "plan-triangle map" in handoff


def test_van_count_answer_is_retained_and_keeps_plan_setup_in_context(tmp_path: Path) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="King County" state=WA outbreak=covid')
    assert terminal.scenario is not None
    terminal.scenario.add_artifact(Artifact(kind="synthetic_population", producer="DataAgent"))

    response = terminal.execute("3 vans")

    assert terminal.scenario.request.mobile_units == 3
    assert terminal.scenario.request.minimum_mobile_units == 3
    assert "3 mobile vans" in response
    assert "all eligible locations" in response
    assert "underserved/MUA-P access" in response


def test_ai_turn_intent_routes_possessive_fleet_size_without_regex_wording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """"My two vans" is model-extracted rather than constrained by regex phrasing."""

    class IntentLLM:
        def structured(self, _prompt: str, schema: type):
            if schema is TurnIntent:
                return schema(routing_requested=True, route_candidate_id="triangle_05", route_van_count=2, agents=["route"])
            return schema()

        def text(self, _prompt: str) -> str:
            return "Routing triangle_05 with 2 vans."

    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), master=MasterAgent(llm=IntentLLM()))
    terminal.execute('/new city="Hinds County" state=MS')
    assert terminal.scenario is not None
    terminal.scenario.candidates["triangle_05"] = PlacementCandidate(
        id="triangle_05", source="triangle", title="triangle_05", site_ids=["site-a"], metrics={"fleet_cap": "4"},
    )
    demand = tmp_path / "site_demand_estimates.csv"
    demand.write_text("placeholder", encoding="utf-8")
    artifact = terminal.scenario.add_artifact(Artifact(kind="site_demand", producer="test", paths={"csv": str(demand)}))
    terminal.scenario.candidates["triangle_05"].demand_artifact_id = artifact.id
    fleets: list[int | None] = []
    monkeypatch.setattr(terminal.operations, "queue_default_route", lambda _scenario, *, van_count=None: fleets.append(van_count))

    response = terminal.execute("I actually like triangle_05. Can you route my two vans?")

    assert fleets == [2]
    assert response == "Routing triangle_05 with 2 vans."


def test_route_correction_uses_model_authorization_without_task_array(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A semantic routing flag authorizes routing the saved candidate."""

    class IncompleteIntentLLM:
        def structured(self, _prompt: str, schema: type):
            if schema is TurnIntent:
                return schema(routing_requested=True, route_van_count=2)
            return schema()

        def text(self, _prompt: str) -> str:
            return "Routing triangle_05 with 2 vans."

    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), master=MasterAgent(llm=IncompleteIntentLLM()))
    terminal.execute('/new city="Hinds County" state=MS')
    assert terminal.scenario is not None
    demand = tmp_path / "site_demand_estimates.csv"
    demand.write_text("placeholder", encoding="utf-8")
    artifact = terminal.scenario.add_artifact(Artifact(kind="site_demand", producer="test", paths={"csv": str(demand)}))
    terminal.scenario.add_candidate(PlacementCandidate(
        id="triangle_05", source="triangle", title="triangle_05", site_ids=["site-a"], demand_artifact_id=artifact.id,
    ))
    terminal.scenario.select_candidate("triangle_05")
    fleets: list[int | None] = []
    monkeypatch.setattr(terminal.operations, "queue_default_route", lambda _scenario, *, van_count=None: fleets.append(van_count))

    response = terminal.execute("sorry i said 2 vans. route my TWO vans please.")

    assert fleets == [2]
    assert "Routing triangle_05 with 2 vans" in response


def test_plain_language_optimize_uses_prepared_artifacts_and_queues_triangle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Optimization should not detour through a manual candidate prompt."""

    population, legs, pois = (tmp_path / "population.csv", tmp_path / "weekly_trip_legs.csv", tmp_path / "pois.csv")
    for path in (population, legs, pois):
        path.write_text("placeholder", encoding="utf-8")
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    terminal.scenario.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population)}))
    terminal.scenario.add_artifact(Artifact(kind="weekly_mobility", producer="test", paths={"legs": str(legs), "poi_csv": str(pois)}))
    queued = []
    monkeypatch.setattr(terminal.operations, "queue_triangle", lambda scenario, request: queued.append(request))

    response = terminal.execute("please optimize this plan")

    assert "Running the placement optimizer now" in response
    assert len(queued) == 1
    assert queued[0].trip_legs_csv == str(legs)
    assert queued[0].poi_csv == str(pois)


def test_planning_answers_build_mobility_then_triangle_with_user_range(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The post-population handoff is itself authorization; it is not a dead end."""

    population = tmp_path / "population.csv"
    population.write_text("placeholder", encoding="utf-8")
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    terminal.scenario.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population)}))
    queued = []
    monkeypatch.setattr(terminal.operations, "queue_mobility_and_triangle", lambda scenario, request, *, population_limit: queued.append((request, population_limit)))

    response = terminal.execute("yup, compare 1-6, keep the depots default, and emphasize mua regions")

    assert "10,000-agent sample" in response
    assert len(queued) == 1
    request, population_limit = queued[0]
    assert (request.k_min, request.k_max, population_limit) == (1, 6, 10_000)
    assert request.depot_policy == "fixed_default_depots"
    assert request.recommended_profile_id == "triangle_07"
    assert terminal.scenario.request.planning_emphasis == "mua"


def test_named_triangle_with_routing_request_selects_and_queues_default_route(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    demand = terminal.scenario.add_artifact(Artifact(kind="site_demand", producer="test", paths={"csv": str(tmp_path / "demand.csv")}))
    terminal.scenario.add_candidate(PlacementCandidate(id="triangle_08", source="triangle", title="triangle_08", demand_artifact_id=demand.id))
    queued = []
    monkeypatch.setattr(terminal.operations, "queue_default_route", lambda scenario: queued.append(scenario.selected_candidate_id))

    response = terminal.execute("I actually like triangle 8. Can you generate me a routing plan?")

    assert terminal.scenario.selected_candidate_id == "triangle_08"
    assert queued == ["triangle_08"]
    assert "Selected triangle_08" in response


def test_default_data_confirmation_routes_the_already_selected_triangle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    demand = terminal.scenario.add_artifact(Artifact(kind="site_demand", producer="test", paths={"csv": str(tmp_path / "demand.csv")}))
    terminal.scenario.add_candidate(PlacementCandidate(id="triangle_08", source="triangle", title="triangle_08", demand_artifact_id=demand.id))
    terminal.scenario.select_candidate("triangle_08")
    queued = []
    monkeypatch.setattr(terminal.operations, "queue_default_route", lambda scenario: queued.append(scenario.selected_candidate_id))

    response = terminal.execute("yes, I confirm to use the default data")

    assert queued == ["triangle_08"]
    assert "Selected triangle_08" in response


def test_routing_request_uses_an_explicit_van_count_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    demand = terminal.scenario.add_artifact(Artifact(kind="site_demand", producer="test", paths={"csv": str(tmp_path / "demand.csv")}))
    terminal.scenario.add_candidate(PlacementCandidate(id="triangle_08", source="triangle", title="triangle_08", demand_artifact_id=demand.id))
    queued = []
    monkeypatch.setattr(terminal.operations, "queue_default_route", lambda scenario, *, van_count=None: queued.append((scenario.selected_candidate_id, van_count)))

    response = terminal.execute("remake the routing for triangle 8 using 2 vans")

    assert queued == [("triangle_08", 2)]
    assert "2 vans" in response


def test_link_abm_creates_an_editable_site_uptake_request(tmp_path: Path) -> None:
    population, demand, model = tmp_path / "population.csv", tmp_path / "site_demand.csv", tmp_path / "model.json"
    population.write_text("agent_id,home_longitude,home_latitude,vaccinated\n1,-90,32,0\n", encoding="utf-8")
    demand.write_text("site_id,longitude,latitude,estimated_vaccine_users\nsite-a,-90.1,32.1,10\n", encoding="utf-8")
    model.write_text(json.dumps({"format": "vaxim.synthetic-vaccination-behavior/v1", "features": ["intercept"], "coefficients": [0], "posterior_std": [0.1], "campaign_horizon_days": 30, "training_rows": 1, "observed_rate": 0, "seed": 0}), encoding="utf-8")
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    terminal.scenario.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population)}))
    demand_artifact = terminal.scenario.add_artifact(Artifact(kind="site_demand", producer="test", paths={"csv": str(demand)}))
    terminal.scenario.add_candidate(PlacementCandidate(id="triangle_08", source="triangle", title="triangle_08", demand_artifact_id=demand_artifact.id))
    terminal.scenario.select_candidate("triangle_08")

    response = terminal.execute(f'/link-abm "{model}"')

    assert "Linked the Bayesian proxy" in response
    linked = next(a for a in terminal.scenario.artifacts.values() if a.kind == "abm_uptake_request")
    request_path = Path(linked.paths["json"])
    assert terminal.scenario.scenario_id in str(request_path)
    request = json.loads(request_path.read_text(encoding="utf-8"))
    assert request["outlets"] == [{"outlet_id": "site-a", "kind": "van", "longitude": -90.1, "latitude": 32.1, "daily_capacity": 1000, "open_days": [], "label": "Location 1"}]
    assert request["seeds"] == list(range(10))
    assert "integrated_animation" not in request


@pytest.mark.parametrize("message", [
    "run the simulation", "run the ABM", "simulate uptake", "rank the popularity of each site",
])
def test_common_uptake_phrasings_start_the_single_abm_workflow(message: str) -> None:
    assert MasterTerminal._natural_abm_setup_requested(message)


def test_natural_language_abm_request_links_and_queues_uptake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    terminal.scenario.add_candidate(PlacementCandidate(id="triangle_08", source="triangle", title="triangle_08"))
    terminal.scenario.select_candidate("triangle_08")
    model, request = tmp_path / "model.json", tmp_path / "uptake.json"
    model.write_text(json.dumps({"format": "vaxim.synthetic-vaccination-behavior/v1", "features": ["intercept"], "coefficients": [0], "posterior_std": [0.1], "campaign_horizon_days": 30, "training_rows": 1, "observed_rate": 0, "seed": 0}), encoding="utf-8")
    request.write_text(json.dumps({"population_csv": "population.csv", "behavior_model_path": str(model), "outlets": [], "output_dir": "uptake"}), encoding="utf-8")
    queued = []
    monkeypatch.setattr(terminal, "_find_behavior_model", lambda _scenario: model)
    monkeypatch.setattr(terminal.operations, "link_abm", lambda _scenario, _model: request)
    monkeypatch.setattr(terminal.operations, "queue_uptake", lambda _scenario, payload: (queued.append(payload) or JobRecord(kind="simulate_uptake")))

    response = terminal.execute("Please link the ABM and run the site uptake simulation")

    assert len(queued) == 1
    assert "Linked the saved Bayesian proxy" in response


def test_site_question_reads_the_latest_abm_summary(tmp_path: Path) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    terminal.scenario.selected_candidate_id = "triangle_08"
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"metrics": {"vaccinated": {"mean": 12}, "unmet_capacity": {"mean": 3}, "no_visit": {"mean": 8}}, "site_arrivals": {"site-b": {"vaccinated": 4}, "site-a": {"vaccinated": 9}}}), encoding="utf-8")
    terminal.scenario.add_artifact(Artifact(kind="uptake_simulation", producer="test", paths={"summary": str(summary)}))

    response = terminal.execute("Which sites had the most simulated uptake?")

    assert "MUA parking site has the highest relative simulated uptake" in response
    assert "capacity pressure" in response
    assert "9 simulated vaccinations" not in response
    assert "3.0" not in response


def test_site_question_without_abm_output_cannot_be_hallucinated_by_llm(tmp_path: Path) -> None:
    class HallucinatingLLM:
        def structured(self, _prompt: str, schema: type):
            return schema()

        def text(self, _prompt: str) -> str:
            return "I pulled live uptake and triangle_01 administered 12% of county doses."

    terminal = MasterTerminal(
        ScenarioStore(tmp_path / "scenarios"), master=MasterAgent(llm=HallucinatingLLM())
    )
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    terminal.scenario.add_candidate(PlacementCandidate(id="triangle_01", source="triangle", title="triangle_01"))
    terminal.scenario.select_candidate("triangle_01")

    response = terminal.execute("Can you tell me how the vaccine uptake looks then rank the popularity of each site?")

    assert "no completed site-level uptake simulation" in response
    assert "have not pulled live county vaccination figures" in response
    assert "12%" not in response


def test_capacity_question_does_not_repeat_the_uptake_ranking(tmp_path: Path) -> None:
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    terminal.scenario.selected_candidate_id = "triangle_08"
    summary = tmp_path / "summary.json"
    summary.write_text(json.dumps({"metrics": {"vaccinated": {"mean": 12}, "unmet_capacity": {"mean": 0}, "no_visit": {"mean": 8}}, "site_arrivals": {"site-a": {"vaccinated": 9}}}), encoding="utf-8")
    terminal.scenario.add_artifact(Artifact(kind="uptake_simulation", producer="test", paths={"summary": str(summary)}))

    response = terminal.execute("Which sites had unmet capacity?")

    assert "no network-level capacity shortfall" in response
    assert "site-a" not in response


def test_store_marks_running_job_interrupted_on_resume(tmp_path: Path) -> None:
    store, scenario = ScenarioStore(tmp_path / "scenarios"), Scenario()
    job = scenario.add_job(__import__("vaxim.deployment.scenario", fromlist=["JobRecord"]).JobRecord(kind="population"))
    job.set_status("running")
    store.save(scenario)
    resumed = store.load(scenario.scenario_id)
    assert resumed.jobs[job.id].status == "interrupted"


def test_job_runner_persists_an_explicitly_submitted_job(tmp_path: Path) -> None:
    store, scenario = ScenarioStore(tmp_path / "scenarios"), Scenario()
    runner = ManagedJobRunner(store, max_workers=1)
    job = runner.submit(scenario, "test", lambda: ([], "done"))
    runner._futures[job.id].result(timeout=5)
    assert store.load(scenario.scenario_id).jobs[job.id].status == "succeeded"


def test_terminal_queues_behavior_training_only_after_explicit_command(tmp_path: Path) -> None:
    population = tmp_path / "population.csv"
    with population.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["agent_id", "home_longitude", "home_latitude", "vaccinated", "age_group", "health_insured", "role"])
        writer.writeheader(); writer.writerows([
            {"agent_id": "1", "home_longitude": "0", "home_latitude": "0", "vaccinated": "0", "age_group": "18-29", "health_insured": "0", "role": "worker"},
            {"agent_id": "2", "home_longitude": "1", "home_latitude": "1", "vaccinated": "1", "age_group": "65+", "health_insured": "1", "role": "nonworker"},
        ])
    request = tmp_path / "behavior.json"
    request.write_text(json.dumps({"population_csv": str(population), "output_dir": str(tmp_path / "behavior"), "campaign_horizon_days": 3}), encoding="utf-8")
    terminal = MasterTerminal(ScenarioStore(tmp_path / "scenarios"), use_llm=False)
    terminal.execute('/new city="Hinds County" state=MS outbreak=measles')
    assert terminal.scenario is not None
    terminal.scenario.add_artifact(Artifact(
        kind="study_validation", producer="test",
        summary={"location": {"name": "Hinds County, MS", "valid": True}, "disease": {"disease": "measles", "infectious": True, "has_vaccine": True}},
    ))
    assert not terminal.scenario.jobs
    response = terminal.execute(f'/train-behavior "{request}"')
    assert len(terminal.scenario.jobs) == 1, response
    job_id = next(iter(terminal.scenario.jobs))
    terminal.jobs._futures[job_id].result(timeout=10)
    assert terminal.scenario is not None
    assert terminal.scenario.jobs[job_id].status == "succeeded"
    assert terminal.scenario.behavior_models
