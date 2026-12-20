"""Semantic conversation contracts; these do not pretend to test a live provider."""
from pathlib import Path

import pytest

from vaxim.deployment.agent_contracts import TurnIntent, ClarificationTurnIntent
from vaxim.deployment.agent_intent import _authorized_actions
from vaxim.deployment.agents import MasterAgent
from vaxim.deployment.runtime import SpecialistResult
from vaxim.deployment.scenario import AutonomousRun, AutonomousStep, Scenario, ScenarioStore, PlacementCandidate
from vaxim.deployment.supervisor import AutonomousSupervisor


class Model:
    def __init__(self, **intent):
        self.intent = intent
        self.prompts = []

    def structured(self, prompt, schema):
        self.prompts.append(prompt)
        return schema(**self.intent)

    def text(self, prompt):
        self.prompts.append(prompt)
        return "A contextual response from the conversational model."


def runner(tmp_path, model, scenario=None, specialists=None):
    scenario = scenario or Scenario()
    master = MasterAgent(llm=model, specialists=specialists)
    return AutonomousSupervisor(master=master, scenario=scenario,
                                store=ScenarioStore(tmp_path), operations=None, jobs=None,
                                registry=master.registry)


@pytest.mark.parametrize("message", [
    "what can you do?", "thanks", "hello", "what does routing mean?",
    "How does optimization work?", "Don't run the simulation; explain it.",
    "Can you compare what coverage and equity mean?", "What is synthetic population?",
])
def test_conversation_never_becomes_failed_workflow(tmp_path, message):
    model = Model(turn_kind="conversation")
    supervisor = runner(tmp_path, model)
    response = supervisor.run(message)
    assert response == "A contextual response from the conversational model."
    assert not supervisor.scenario.autonomous_runs
    assert not supervisor.scenario.jobs
    assert len([h for h in supervisor.scenario.history if h["role"] == "master"]) == 1


def test_negated_keyword_cannot_override_semantic_actions():
    intent = TurnIntent(turn_kind="work", tasks=[])
    intent._model_parsed = True
    assert not _authorized_actions(intent, "Don't run optimization or route anything", Scenario())


def test_provider_failure_enables_keyword_recovery(tmp_path):
    class Unavailable(Model):
        def structured(self, *_args):
            raise RuntimeError("provider unavailable")

    supervisor = runner(tmp_path, Unavailable())
    message = "Create a vaccination plan for Hinds County, MS"
    intent = supervisor.master.extract_turn_intent(message, supervisor.scenario)
    assert intent._provider_failed and not intent.model_parsed
    assert (intent.city, intent.state) == ("Hinds County", "MS")
    assert "prepare_population" in _authorized_actions(intent, message, supervisor.scenario)


def test_invalid_primary_schema_uses_secondary_model(monkeypatch):
    from vaxim.deployment.gemini import GeminiLLM
    llm = GeminiLLM.__new__(GeminiLLM)
    llm.model, llm.gemini_model, llm.fallback_callback = "primary", "secondary", None
    calls = []
    monkeypatch.setattr(llm, "_groq_text", lambda *a: (calls.append("primary"), '{"turn_kind":"invalid"}')[1])
    monkeypatch.setattr(llm, "_gemini_text", lambda *a: (calls.append("secondary"), '{"turn_kind":"conversation"}')[1])
    intent = llm.structured("Explain the planner", TurnIntent)
    assert intent.turn_kind == "conversation"
    assert calls == ["primary", "secondary"]


def test_invalid_primary_and_secondary_schema_use_openai_fallback(monkeypatch):
    from vaxim.deployment.gemini import GeminiLLM
    llm = GeminiLLM.__new__(GeminiLLM)
    llm.model, llm.gemini_model, llm.openai_model, llm.fallback_callback = "primary", "secondary", "nano", None
    calls = []
    monkeypatch.setattr(llm, "_groq_text", lambda *a: (calls.append("primary"), '{"turn_kind":"invalid"}')[1])
    monkeypatch.setattr(llm, "_gemini_text", lambda *a: (calls.append("secondary"), '{"turn_kind":"invalid"}')[1])
    monkeypatch.setattr(llm, "_openai_text", lambda *a: (calls.append("openai"), '{"turn_kind":"conversation"}')[1])
    intent = llm.structured("Explain the planner", TurnIntent)
    assert intent.turn_kind == "conversation"
    assert calls == ["primary", "secondary", "openai"]


def test_infection_comparison_and_restart_reach_comparison_specialist(tmp_path):
    class ABM:
        name = "abm"
        def __init__(self):
            self.calls = []
        def handle(self, *args, task, **kwargs):
            self.calls.append(task.actions)
            return SpecialistResult(summary="Paired experiment completed")

    abm = ABM()
    model = Model(turn_kind="work", tasks=[dict(specialist="abm", actions=["compare_infection"])])
    supervisor = runner(tmp_path, model, specialists=[abm])
    supervisor.run("How is infection impacted with and without the plan?")
    supervisor.run("Restart both infection scenarios and compare the aggregate counts again")
    assert abm.calls == [["compare_infection"], ["compare_infection"]]
    assert len(supervisor.scenario.autonomous_runs) == 2


def test_location_switch_and_short_city_answer_persist(tmp_path):
    scenario = Scenario()
    scenario.update_request(city="Hinds County", state="MS")
    model = Model(turn_kind="work", city="Riverside", state="CA", plan_requested=True)
    master = MasterAgent(llm=model)
    intent = master.extract_turn_intent("actually, can you do riverside, california?", scenario)
    master.record_user_facts("actually, can you do riverside, california?", scenario, intent=intent)
    assert (scenario.request.city, scenario.request.state) == ("Riverside", "CA")
    model.intent = dict(turn_kind="work", city="Riverside", state="CA", geography_scope="city", resume_pending=True)
    intent = master.extract_turn_intent("city", scenario)
    master.record_user_facts("city", scenario, intent=intent)
    assert (scenario.request.city, scenario.request.state) == ("Riverside", "CA")
    assert scenario.request.geography_scope == "city"


def test_scope_answer_resolves_omitted_place_from_saved_context():
    scenario = Scenario()
    scenario.update_request(city="Riverside", state="CA")
    master = MasterAgent(llm=Model(turn_kind="work", geography_scope="county", resume_pending=True))
    intent = master.extract_turn_intent("the county please", scenario)
    master.record_user_facts("the county please", scenario, intent=intent)
    assert (scenario.request.city, scenario.request.state, scenario.request.geography_scope) == ("Riverside County", "CA", "county")


def test_partial_choice_is_saved_without_redundant_resume_flag():
    scenario = Scenario()
    master = MasterAgent(llm=Model(turn_kind="work", planning_emphasis="coverage"))
    master.record_user_facts("Coverage matters most", scenario)
    assert scenario.request.planning_emphasis == "coverage"


def test_pending_choices_merge_with_new_simulation_work(tmp_path):
    class Agent:
        def __init__(self, name):
            self.name = name
            self.calls = []

        def handle(self, *args, task, **kwargs):
            self.calls.append(task.actions)
            return SpecialistResult(summary=f"{self.name} completed")

    scenario = Scenario()
    scenario.update_request(city="Riverside City", state="CA")
    scenario.autonomous_runs["previous"] = AutonomousRun(status="blocked", prompt="create plan", steps=[
        AutonomousStep(specialist="route", actions=["route"], status="blocked"),
    ])
    model = Model(turn_kind="work", resume_pending=True, route_candidate_id="triangle_05", route_van_count=2,
                  tasks=[dict(specialist="route", actions=["select_candidate", "route"]),
                         dict(specialist="abm", actions=["simulate_uptake"]),
                         dict(specialist="results", actions=["inspect"])])
    route, abm, results = [Agent(name) for name in ("route", "abm", "results")]
    supervisor = runner(tmp_path, model, scenario, [route, abm, results])
    supervisor.run("Use triangle five with two vans and simulate attendance and demographics")
    assert route.calls and abm.calls and results.calls
    assert list(scenario.autonomous_runs.values())[-1].status == "complete"


def test_partial_planning_choice_and_duration_survive_followup():
    scenario = Scenario()
    model = Model(turn_kind="work", resume_pending=True, planning_emphasis="coverage", planning_horizon_days=45)
    master = MasterAgent(llm=model)
    intent = master.extract_turn_intent("Coverage matters most, over 45 days", scenario)
    master.record_user_facts("Coverage matters most, over 45 days", scenario, intent=intent)
    assert scenario.request.planning_emphasis == "coverage"
    assert scenario.request.planning_horizon_days == 45


def test_conversation_does_not_mutate_facts_even_if_model_returns_them():
    scenario = Scenario()
    master = MasterAgent(llm=Model(turn_kind="conversation", city="Riverside", state="CA"))
    master.record_user_facts("How does a plan for Riverside, CA work?", scenario)
    assert scenario.request.city is None


def test_empty_offline_turn_is_answered_without_failed_run(tmp_path):
    supervisor = runner(tmp_path, None)
    response = supervisor.run("what can you do?")
    assert "No supported" not in response
    assert not supervisor.scenario.autonomous_runs


def test_routing_budget_cannot_invalidate_placement_from_model_misclassification():
    scenario = Scenario()
    scenario.update_request(city="Riverside", state="CA", geography_scope="city", minimum_mobile_units=1, mobile_units=6)
    scenario.add_candidate(PlacementCandidate(id="triangle_05", source="triangle", title="Triangle 5"))
    master = MasterAgent(llm=Model(turn_kind="work", plan_requested=True, minimum_mobile_units=1,
                                  mobile_units=2, route_candidate_id="triangle_05", route_van_count=2,
                                  tasks=[dict(specialist="route", actions=["select_candidate", "route"])]))
    intent = master.record_user_facts("triangle 5. My budget is 2 vans, route them and run a simulation to rank the popularity of each site and demographic/access patterns.", scenario)
    assert scenario.request.mobile_units == 6
    assert "triangle_05" in scenario.candidates
    assert intent.plan_requested is False


def _pending_city_county_question():
    scenario = Scenario()
    scenario.update_request(city="Riverside", state="CA")
    scenario.autonomous_runs["pending"] = AutonomousRun(
        prompt="create a vax plan for riverside california", status="blocked",
        terminal_reason="The study geography is ambiguous.",
        next_step="Do you mean Riverside County, CA, or the city of Riverside, CA?",
        steps=[AutonomousStep(specialist="validation", status="blocked", check="The study geography is ambiguous."),
               AutonomousStep(specialist="data", actions=["prepare_population"])],
    )
    return scenario


@pytest.mark.parametrize("message,scope,city", [
    ("city", "city", "Riverside"), ("the city please.", "city", "Riverside"),
    ("riverside city.", "city", "Riverside"), ("city of riverside", "city", "Riverside"),
    ("county", "county", "Riverside County"), ("the county, please", "county", "Riverside County"),
    ("the urban one", "city", "Riverside"), ("the larger surrounding area", "county", "Riverside County"),
])
def test_pending_geography_answer_uses_model_interpretation_only(message, scope, city, monkeypatch):
    from vaxim.deployment import agents
    def reject_keyword_parsing(*_args):
        raise AssertionError("Pending replies must not use deterministic intake or keyword parsing.")
    monkeypatch.setattr(agents, "_fallback_intake", reject_keyword_parsing)
    monkeypatch.setattr(agents, "_fallback_tasks", reject_keyword_parsing)
    scenario = _pending_city_county_question()
    model = Model(turn_kind="work", geography_scope=scope, resume_pending=True)
    master = MasterAgent(llm=model)
    intent = master.record_user_facts(message, scenario)
    assert (scenario.request.city, scenario.request.geography_scope) == (city, scope)
    assert intent.resume_pending and intent.turn_kind == "work"
    assert intent.model_parsed
    assert len(model.prompts) == 1
    assert "Unresolved question:" in model.prompts[0]


def test_literal_city_answer_resumes_validation_and_authorized_population(tmp_path):
    from vaxim.deployment.agents import ValidationAgent
    class Checker:
        def ambiguous_location(self, *_args):
            raise AssertionError("The city/county question has already been answered.")
        def validate_location(self, city, state):
            return (city, state) == ("Riverside", "CA")
    class Data:
        name = "data"
        def __init__(self):
            self.calls = 0
        def handle(self, message, scenario, **kwargs):
            self.calls += 1
            assert scenario.request.geography_scope == "city"
            assert "prepare_population" in kwargs["context"].authorizations
            return SpecialistResult(summary="Prepared the Riverside city population.")
    scenario = _pending_city_county_question()
    data = Data()
    model = Model(turn_kind="work", geography_scope="city", resume_pending=True)
    supervisor = runner(tmp_path, model, scenario,
                        [ValidationAgent(Checker()), data])
    supervisor.run("city")
    assert data.calls == 1
    run = next(reversed(scenario.autonomous_runs.values()))
    assert run.status == "complete"
    assert [step.status for step in run.steps] == ["succeeded", "succeeded"]
    assert len(model.prompts) == 2  # One live-style interpretation, then composition.


@pytest.mark.parametrize("message", ["What is a city?", "not the city", "city or county", "city, but change the plan"])
def test_geography_answer_does_not_override_model_uncertainty(message):
    scenario = _pending_city_county_question()
    model = Model(turn_kind="conversation", geography_scope=None, resume_pending=False)
    intent = MasterAgent(llm=model).record_user_facts(message, scenario)
    assert intent.model_parsed and len(model.prompts) == 1
    assert scenario.request.geography_scope is None


def test_pending_city_reply_cannot_fall_back_to_keyword_parsing_when_ai_fails(tmp_path):
    class Unavailable(Model):
        def structured(self, *_args):
            raise RuntimeError("provider unavailable")
    scenario = _pending_city_county_question()
    supervisor = runner(tmp_path, Unavailable(), scenario)
    response = supervisor.run("city")
    assert "AI planning service is temporarily unavailable" in response
    assert scenario.request.geography_scope is None
    assert len(scenario.autonomous_runs) == 1


def test_clarification_schema_requires_an_explicit_ai_scope_decision():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        ClarificationTurnIntent(turn_kind="work", resume_pending=True)
    intent = ClarificationTurnIntent(turn_kind="conversation", resume_pending=False, geography_scope=None)
    assert intent.geography_scope is None
