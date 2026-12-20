from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def disable_user_demo_cache(monkeypatch):
    """Operation tests must not consume artifacts from the developer's checkout."""
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "0")

from vaxim.deployment.agents import MasterAgent, TurnIntent, _fallback_intake
from vaxim.deployment.agent_intent import _action_is_explicit, _authorized_actions
from vaxim.deployment.commands import CommandAdapter
from vaxim.deployment.jobs import ManagedJobRunner
from vaxim.deployment.models import EpidemiologyBrief
from vaxim.deployment.operations import PopulationRequest, TriangleRequest, UptakeRequest
from vaxim.deployment.runtime import AgentContext, ScenarioToolRegistry, SpecialistToolError
from vaxim.deployment.scenario import Artifact, JobRecord, PlacementCandidate, Scenario, ScenarioStore


class Checker:
    def __init__(self, *, location: bool = True, has_vaccine: bool = True) -> None:
        self.location = location
        self.has_vaccine = has_vaccine

    def validate_location(self, _city: str, _state: str) -> bool:
        return self.location

    def vaccine_fact(self, disease: str):
        return {
            "disease": disease.casefold(), "infectious": True,
            "has_vaccine": self.has_vaccine, "source": "https://example.test/vaccine",
        }


class FakeOperations:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    @staticmethod
    def _job(scenario: Scenario, kind: str) -> JobRecord:
        return scenario.add_job(JobRecord(kind=kind))

    def queue_data_preparation(self, scenario: Scenario, *, county: str, state: str, data_dir: str = "data"):
        self.calls.append(("population", (county, state, data_dir)))
        return self._job(scenario, "build_synthetic_population")

    def queue_triangle(self, scenario: Scenario, request: TriangleRequest):
        self.calls.append(("triangle", request))
        return self._job(scenario, "triangle_frontier")

    def queue_mobility_and_triangle(self, scenario: Scenario, request: TriangleRequest, *, population_limit: int):
        self.calls.append(("mobility_triangle", (request, population_limit)))
        return self._job(scenario, "mobility_and_triangle_frontier")

    def queue_default_route(self, scenario: Scenario, *, van_count: int | None = None):
        self.calls.append(("route", van_count))
        return self._job(scenario, "route_selected_triangle")


def context(tmp_path: Path, scenario: Scenario, operations: FakeOperations, registry: ScenarioToolRegistry) -> AgentContext:
    store = ScenarioStore(tmp_path / "scenarios")
    jobs = SimpleNamespace(cancel=lambda *_args: None)
    return AgentContext(
        scenario=scenario, store=store, operations=operations, jobs=jobs,
        user_message="", registry=registry,
    )


def validated_scenario() -> Scenario:
    scenario = Scenario()
    scenario.update_request(city="Hinds County", state="MS", outbreak="measles")
    scenario.add_artifact(Artifact(
        kind="study_validation", producer="test",
        summary={
            "location": {"name": "Hinds County, MS", "valid": True},
            "disease": {"disease": "measles", "recognized": True, "has_vaccine": True},
        },
    ))
    return scenario


def test_failed_location_validation_can_be_retried_for_same_county(tmp_path: Path) -> None:
    scenario = Scenario()
    scenario.update_request(city="Hinds County", state="MS")
    scenario.add_artifact(Artifact(
        kind="study_validation", producer="test",
        summary={"location": {"name": "Hinds County, MS", "valid": False}, "disease": {"disease": ""}},
    ))
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=Checker())
    ctx = context(tmp_path, scenario, operations, registry)

    validated = registry.validate(ctx)
    assert scenario.artifacts[validated.artifact_ids[0]].summary["location"]["valid"] is True
    ctx.authorizations.add("prepare_population")
    registry.prepare_population(ctx)
    assert operations.calls == [("population", ("Hinds County", "MS", "data"))]


def test_structured_dispatch_uses_model_declared_specialists(tmp_path: Path) -> None:
    class LLM:
        def structured(self, _prompt: str, schema: type):
            return schema(tasks=[
                {"specialist": "optimize", "intent": "optimize this plan", "actions": ["optimize"]},
                {"specialist": "abm", "intent": "invented", "actions": ["simulate_uptake"]},
            ])

    scenario = validated_scenario()
    population, legs, pois = tmp_path / "population.csv", tmp_path / "legs.csv", tmp_path / "pois.csv"
    for path in (population, legs, pois):
        path.write_text("fixture", encoding="utf-8")
    scenario.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population)}))
    scenario.add_artifact(Artifact(kind="weekly_mobility", producer="test", paths={"legs": str(legs), "poi_csv": str(pois)}))
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=Checker())
    agent = MasterAgent(llm=LLM(), registry=registry)
    ctx = context(tmp_path, scenario, operations, registry)

    intent = agent.extract_turn_intent("please optimize this plan", scenario)
    results = agent.dispatch("please optimize this plan", scenario, intent=intent, context=ctx)

    assert [name for name, _ in operations.calls] == ["triangle"]
    assert any("ABM" in result.summary for result in results)
    assert "simulate_uptake" in ctx.authorizations


def test_model_failure_uses_narrow_operational_fallback(tmp_path: Path) -> None:
    class BrokenLLM:
        def structured(self, _prompt: str, _schema: type):
            raise RuntimeError("provider unavailable")

    scenario = validated_scenario()
    population = tmp_path / "population.csv"
    population.write_text("fixture", encoding="utf-8")
    scenario.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population)}))
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=Checker())
    agent = MasterAgent(llm=BrokenLLM(), registry=registry)
    ctx = context(tmp_path, scenario, operations, registry)

    intent = agent.extract_turn_intent("run the optimizer", scenario)
    agent.dispatch("run the optimizer", scenario, intent=intent, context=ctx)

    assert intent.model_parsed is False
    assert operations.calls[0][0] == "mobility_triangle"


def test_simulate_uptake_reuses_saved_behavior_model_without_separate_link_authorization() -> None:
    scenario = validated_scenario()
    message = "Simulate uptake and rank each site by popularity."

    assert _action_is_explicit("simulate_uptake", message, scenario)
    actions = _authorized_actions(TurnIntent(), message, scenario)

    assert {"simulate_uptake", "link_abm"} <= actions


def test_offline_parser_keeps_bare_simulate_in_combined_route_request() -> None:
    scenario = validated_scenario()
    scenario.add_candidate(PlacementCandidate(id="triangle_05", source="triangle", title="triangle_05"))
    message = (
        "I choose triangle 5. Go ahead and route for 30 days and 2 vans, "
        "and simulate, then rank the popularity of each site."
    )

    actions = _authorized_actions(TurnIntent(), message, scenario)

    assert {"select_candidate", "route", "simulate_uptake", "link_abm", "inspect"} <= actions


def test_combined_triangle_route_and_uptake_request_keeps_every_explicit_action() -> None:
    scenario = validated_scenario()
    scenario.add_candidate(PlacementCandidate(id="triangle_04", source="triangle", title="triangle_04"))
    message = "Regenerate routes, animation, and uptake for triangle 4."

    actions = _authorized_actions(TurnIntent(), message, scenario)

    assert {"select_candidate", "route", "simulate_uptake", "link_abm"} <= actions


def test_model_declared_planning_action_queues_optimizer_without_phrase_gate(tmp_path: Path) -> None:
    """The model, rather than keyword checks, owns specialist/action dispatch."""

    class LLM:
        def structured(self, _prompt: str, schema: type):
            return schema(tasks=[
                {"specialist": "optimize", "intent": "run the requested placement plan", "actions": ["optimize"]},
            ], minimum_mobile_units=1, mobile_units=6,
               site_flexibility="fixed_default_depots", planning_emphasis="coverage")

    scenario = validated_scenario()
    population = tmp_path / "population.csv"
    population.write_text("fixture", encoding="utf-8")
    scenario.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population)}))
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=Checker())
    agent = MasterAgent(llm=LLM(), registry=registry)
    ctx = context(tmp_path, scenario, operations, registry)
    message = "Please go ahead."

    intent = agent.extract_turn_intent(message, scenario)
    agent.dispatch(message, scenario, intent=intent, context=ctx)

    assert ctx.authorizations == {"optimize"}
    assert [name for name, _ in operations.calls] == ["mobility_triangle"]
    request, population_limit = operations.calls[0][1]
    assert population_limit == 10_000
    assert (request.k_min, request.k_max) == (1, 6)
    assert request.depot_policy == "fixed_default_depots"
    assert request.recommended_profile_id == "triangle_01"


def test_model_declared_population_action_for_new_county_is_dispatched(tmp_path: Path) -> None:
    """A structured data task, not phrase matching, starts population preparation."""

    class LLM:
        def structured(self, _prompt: str, schema: type):
            return schema(city="Apache County", state="Arizona", tasks=[
                {"specialist": "data", "intent": "prepare the county population", "actions": ["prepare_population"]},
            ])

    message = "Can you help me create a vax plan for apache county in arizona"
    assert _fallback_intake(message).model_dump(include={"city", "state"}) == {
        "city": "Apache County", "state": "AZ",
    }

    scenario = Scenario()
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=Checker())
    agent = MasterAgent(llm=LLM(), registry=registry)
    # The validation specialist owns the checker used by the shared registry
    # during terminal-style dispatch.
    agent.specialists[0].checker = Checker()
    ctx = context(tmp_path, scenario, operations, registry)

    intent = agent.extract_turn_intent(message, scenario)
    agent.dispatch(message, scenario, intent=intent, context=ctx)

    assert scenario.request.city == "Apache County"
    assert scenario.request.state == "AZ"
    assert operations.calls == [("population", ("Apache County", "AZ", "data"))]
    assert "prepare_population" in ctx.authorizations


def test_structured_intake_uses_the_model_selected_county_scope() -> None:
    class LLM:
        def structured(self, _prompt: str, schema: type):
            return schema(turn_kind="work", city="Hinds", state="Mississippi", geography_scope="county", agents=["data"])

    agent = MasterAgent(llm=LLM())
    scenario = Scenario()
    intent = agent.record_user_facts(
        "Can you help me create a synthetic population for Hinds county in misisipi?",
        scenario,
    )

    assert intent.model_parsed is True
    assert scenario.request.city == "Hinds County"
    assert intent.state == "MS"


def test_structured_intake_preserves_the_model_unresolved_geography() -> None:
    class LLM:
        def structured(self, _prompt: str, schema: type):
            return schema(city="Riverside", state="CA", geography_scope=None, tasks=[
                {"specialist": "data", "intent": "create a plan", "actions": ["prepare_population"]},
            ])

    intent = MasterAgent(llm=LLM()).extract_turn_intent(
        "create a vax plan for riverside, ca", Scenario(),
    )

    assert intent.city == "Riverside"
    assert intent.state == "CA"
    assert intent.geography_scope is None


def test_successful_model_actions_are_not_overridden_by_plan_keywords() -> None:
    class LLM:
        def structured(self, _prompt: str, schema: type):
            return schema(city="Hinds County", state="MS", tasks=[
                {"specialist": "research", "intent": "research", "actions": ["research"]},
                {"specialist": "optimize", "intent": "optimize", "actions": ["optimize"]},
            ])

    scenario = Scenario()
    message = "create a vax plan for Hinds County, MS"
    intent = MasterAgent(llm=LLM()).extract_turn_intent(message, scenario)

    assert _authorized_actions(intent, message, scenario) == {"research", "optimize"}


def test_retry_repairs_a_previously_truncated_county_in_the_active_scenario() -> None:
    scenario = Scenario()
    scenario.update_request(city="Hinds", state="MS")
    agent = MasterAgent()

    agent.record_user_facts(
        "Can you help me create a synthetic population for Hinds county in misisipi?",
        scenario,
    )

    assert scenario.request.city == "Hinds County"
    assert scenario.request.state == "MS"


def test_explicit_plan_location_replaces_previous_scenario_geography() -> None:
    scenario = Scenario()
    scenario.update_request(city="Hinds County", state="MS")
    scenario.add_artifact(Artifact(kind="synthetic_population", producer="test"))

    MasterAgent().record_user_facts("create a vax plan for King County, WA", scenario)

    assert (scenario.request.city, scenario.request.state) == ("King County", "WA")
    assert not scenario.artifacts


def test_structured_plan_intent_authorizes_population_without_population_words(tmp_path: Path) -> None:
    class LLM:
        def structured(self, _prompt: str, schema: type):
            return schema(
                city="Apache County",
                state="Arizona",
                tasks=[{"specialist": "data", "intent": "create a vaccination plan", "actions": ["prepare_population"]}],
            )

    # The misspelling is deliberately outside the deterministic vocabulary;
    # the model's structured plan intent, not a population keyword, drives it.
    message = "Can you help me create a vaccinatin plan for Apache County in Arizona?"
    scenario = Scenario()
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=Checker())
    agent = MasterAgent(llm=LLM(), registry=registry)
    agent.specialists[0].checker = Checker()
    ctx = context(tmp_path, scenario, operations, registry)

    intent = agent.extract_turn_intent(message, scenario)
    agent.dispatch(message, scenario, intent=intent, context=ctx)

    assert operations.calls == [("population", ("Apache County", "AZ", "data"))]


def test_model_declared_work_is_dispatched_without_keyword_authorization(tmp_path: Path) -> None:
    class OvereagerLLM:
        def structured(self, _prompt: str, schema: type):
            return schema(tasks=[{"specialist": "data", "intent": "hello", "actions": ["prepare_population"]}])

    scenario = validated_scenario()
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=Checker())
    agent = MasterAgent(llm=OvereagerLLM(), registry=registry)
    ctx = context(tmp_path, scenario, operations, registry)

    intent = agent.extract_turn_intent("hello", scenario)
    agent.dispatch("hello", scenario, intent=intent, context=ctx)

    assert operations.calls == [("population", ("Hinds County", "MS", "data"))]
    assert ctx.authorizations == {"prepare_population"}


def test_user_facing_llm_prompt_declines_unrelated_requests() -> None:
    class LLM:
        def __init__(self) -> None:
            self.prompt = ""

        def text(self, prompt: str) -> str:
            self.prompt = prompt
            return "I can help with Vaxim vaccination-planning work."

    llm = LLM()
    agent = MasterAgent(llm=llm)

    response = agent.respond("Write me a poem", Scenario(), [])

    assert response == "I can help with Vaxim vaccination-planning work."
    assert "If the user's request is unrelated, politely decline it" in llm.prompt
    assert "do not answer, perform, or pretend to perform the unrelated request" in llm.prompt


def test_user_facing_llm_receives_completed_artifacts_and_full_chat_history(tmp_path: Path) -> None:
    class LLM:
        def __init__(self) -> None:
            self.prompt = ""

        def text(self, prompt: str) -> str:
            self.prompt = prompt
            return "The population is ready."

    population = tmp_path / "Hinds_County_MS_synthetic_population.csv"
    population.write_text("fixture", encoding="utf-8")
    scenario = Scenario()
    scenario.add_artifact(Artifact(
        kind="synthetic_population", producer="test", paths={"csv": str(population)},
    ))
    scenario.append_history("user", "Please create the population.")
    scenario.append_history("master", "The synthetic population is ready.")
    scenario.append_history("user", "I want to compare 1-6 locations.")
    llm = LLM()

    MasterAgent(llm=llm).respond("I want to compare 1-6 locations.", scenario, [])

    assert "Recorded completed artifacts (hard facts):" in llm.prompt
    assert f"synthetic_population: csv={population}" in llm.prompt
    assert "Full active-scenario chat history" in llm.prompt
    assert "[master] The synthetic population is ready." in llm.prompt
    assert "[user] I want to compare 1-6 locations." in llm.prompt


@pytest.mark.parametrize(
    ("checker", "expected"),
    [(Checker(location=False), "could not validate"), (Checker(has_vaccine=False), "vaccine")],
)
def test_validation_stops_dependent_work(tmp_path: Path, checker: Checker, expected: str) -> None:
    scenario = Scenario()
    scenario.update_request(city="Hinds County", state="MS", outbreak="measles")
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=checker)
    ctx = context(tmp_path, scenario, operations, registry)
    ctx.authorizations.add("prepare_population")

    result = registry.validate(ctx)

    assert result.blockers
    assert expected in (result.summary + " " + " ".join(result.blockers)).casefold()
    if expected == "could not validate":
        with pytest.raises(SpecialistToolError):
            registry.prepare_population(ctx)
        assert operations.calls == []
    else:
        # Vaccine eligibility blocks vaccination planning, not the independent
        # population stage when the study location itself is valid.
        registry.prepare_population(ctx)
        assert operations.calls == [("population", ("Hinds County", "MS", "data"))]
        with pytest.raises(SpecialistToolError, match="not eligible"):
            registry.require_valid_study(ctx)


def test_registry_enforces_population_candidate_and_active_job_prerequisites(tmp_path: Path) -> None:
    scenario = validated_scenario()
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=Checker())
    ctx = context(tmp_path, scenario, operations, registry)
    ctx.authorizations.update({"optimize", "route"})
    request = TriangleRequest(
        county="Hinds County", state="MS", trip_legs_csv="", poi_csv="",
        population_csv=str(tmp_path / "missing.csv"), output_dir=str(tmp_path / "out"),
    )
    with pytest.raises(SpecialistToolError, match="population"):
        registry.optimize(ctx, request)
    with pytest.raises(SpecialistToolError, match="candidate"):
        registry.route(ctx)

    scenario.add_job(JobRecord(kind="existing"))
    ctx.authorizations.add("prepare_population")
    with pytest.raises(SpecialistToolError, match="already queued"):
        registry.prepare_population(ctx)


def test_uncited_research_and_absent_behavior_model_are_rejected(tmp_path: Path) -> None:
    scenario = validated_scenario()
    population = tmp_path / "population.csv"
    population.write_text("fixture", encoding="utf-8")
    scenario.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"csv": str(population)}))
    scenario.add_candidate(PlacementCandidate(id="triangle_01", source="triangle", title="one"))
    scenario.select_candidate("triangle_01")
    operations = FakeOperations()
    uncited = EpidemiologyBrief(
        disease="measles", city="Hinds County", state="MS", prevalence_summary="unknown",
        transmission_summary="unknown", epidemic_phase="unknown", sources=[],
    )
    registry = ScenarioToolRegistry(checker=Checker(), researcher=lambda _request: uncited)
    ctx = context(tmp_path, scenario, operations, registry)
    ctx.authorizations.update({"research", "simulate_uptake"})

    with pytest.raises(SpecialistToolError, match="citations"):
        registry.research(ctx)
    request = UptakeRequest(
        population_csv=str(population), behavior_model_path=str(tmp_path / "missing-model.json"),
        outlets=[], output_dir=str(tmp_path / "uptake"),
    )
    with pytest.raises(SpecialistToolError, match="behavior model"):
        registry.simulate_uptake(ctx, request)


def test_failed_managed_job_retains_diagnostic_and_does_not_lock_retry(tmp_path: Path) -> None:
    scenario = validated_scenario()
    store = ScenarioStore(tmp_path / "scenarios")
    runner = ManagedJobRunner(store, max_workers=1)

    def fail():
        raise RuntimeError("fixture failure detail")

    job = runner.submit(scenario, "fixture", fail)
    runner._futures[job.id].result(timeout=5)

    assert job.status == "failed"
    assert job.error == "RuntimeError: fixture failure detail"
    operations = FakeOperations()
    registry = ScenarioToolRegistry(checker=Checker())
    ctx = AgentContext(
        scenario=scenario, store=store, operations=operations, jobs=runner,
        user_message="retry population", registry=registry, authorizations={"prepare_population"},
    )
    result = registry.prepare_population(ctx)
    assert result.job_ids


def test_slash_and_natural_population_share_the_same_operation(tmp_path: Path) -> None:
    natural, command = validated_scenario(), validated_scenario()
    registry = ScenarioToolRegistry(checker=Checker())
    natural_ops, command_ops = FakeOperations(), FakeOperations()

    natural_context = context(tmp_path / "natural", natural, natural_ops, registry)
    natural_agent = MasterAgent(registry=registry)
    message = "generate a synthetic population"
    intent = natural_agent.extract_turn_intent(message, natural)
    natural_agent.dispatch(message, natural, intent=intent, context=natural_context)

    request_path = tmp_path / "population.json"
    request_path.write_text('{"city":"Hinds County","state":"MS"}', encoding="utf-8")
    command_context = context(tmp_path / "command", command, command_ops, registry)
    CommandAdapter(registry).execute("/population", str(request_path), command_context)

    assert [call[0] for call in natural_ops.calls] == ["population"]
    assert [call[0] for call in command_ops.calls] == ["population"]
    assert next(iter(natural.jobs.values())).kind == next(iter(command.jobs.values())).kind == "build_synthetic_population"


def test_request_refinement_preserves_geography_artifacts_until_affected() -> None:
    scenario = validated_scenario()
    population = scenario.add_artifact(Artifact(kind="synthetic_population", producer="test"))
    mobility = scenario.add_artifact(Artifact(kind="weekly_mobility", producer="test"))
    frontier = scenario.add_artifact(Artifact(kind="frontier_csv", producer="test"))
    scenario.add_candidate(PlacementCandidate(id="triangle_01", source="triangle", title="one", artifact_id=frontier.id))

    scenario.update_request(outbreak="mumps")

    assert population.id in scenario.artifacts
    assert mobility.id in scenario.artifacts
    assert frontier.id not in scenario.artifacts
    assert scenario.candidates == {}


def test_retired_workflow_modules_are_not_importable() -> None:
    for name in (
        "vaxim.deployment.pipeline", "vaxim.deployment.workflow", "vaxim.deployment.tools",
        "vaxim.deployment.workflow_models", "vaxim.deployment.checkpoints",
    ):
        assert importlib.util.find_spec(name) is None
