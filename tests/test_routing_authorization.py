"""Exercise combined requests through real specialists and registry guards."""
import pytest

from vaxim.deployment.agents import ABMAgent, MasterAgent, ResultsAgent, RoutingAgent
from vaxim.deployment.agent_contracts import RoutingInputs, TurnIntent
from vaxim.deployment.agent_intent import _authorized_actions
from vaxim.deployment.operations import UptakeRequest
from vaxim.deployment.scenario import Artifact, AutonomousRun, AutonomousStep, JobRecord, PlacementCandidate, Scenario, ScenarioStore
from vaxim.deployment.supervisor import AutonomousSupervisor


REQUEST = "I choose triangle 5, 2 vans, route the vans and simulate this plan. tell me general demographic and access patterns"


class Model:
    def __init__(self, **intent):
        self.intent = intent

    def structured(self, _prompt, schema):
        return schema(**self.intent)


class Operations:
    def __init__(self, directory):
        self.directory = directory
        self.calls = []
        self.model = directory / "behavior.json"
        self.model.write_text("{}", encoding="utf-8")

    def queue_default_route(self, scenario, *, van_count=None):
        self.calls.append(("route", scenario.selected_candidate_id, van_count, scenario.request.planning_horizon_days))
        artifact = scenario.add_artifact(Artifact(kind="route_plan", producer="test", summary={"solver_status": "FEASIBLE"}))
        return scenario.add_job(JobRecord(kind="route_selected_triangle", status="succeeded", artifact_ids=[artifact.id]))

    def link_abm(self, scenario, model):
        self.calls.append(("link", scenario.selected_candidate_id))
        request = UptakeRequest(population_csv="fixture.csv", behavior_model_path=str(model), outlets=[],
                                output_dir=str(self.directory), days=scenario.request.planning_horizon_days)
        path = self.directory / "uptake_request.json"
        path.write_text(request.model_dump_json(), encoding="utf-8")
        return path

    def queue_uptake(self, scenario, request):
        self.calls.append(("simulate", scenario.selected_candidate_id, request.days))
        artifact = scenario.add_artifact(Artifact(kind="uptake_simulation", producer="test",
                                                  summary={"candidate_id": scenario.selected_candidate_id}))
        return scenario.add_job(JobRecord(kind="simulate_uptake", status="succeeded", artifact_ids=[artifact.id]))


def setup(tmp_path, monkeypatch, **model_updates):
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "0")
    scenario = Scenario()
    scenario.update_request(city="Riverside", state="CA", geography_scope="city", minimum_mobile_units=1,
                            mobile_units=6, planning_horizon_days=30, site_flexibility="fixed_default_depots",
                            planning_emphasis="coverage")
    scenario.add_artifact(Artifact(kind="study_validation", producer="test", summary={
        "location": {"name": "Riverside, CA", "valid": True}, "disease": {"disease": ""},
    }))
    scenario.add_candidate(PlacementCandidate(id="triangle_05", source="triangle", title="Triangle 5"))
    previous = AutonomousRun(prompt="explore 1-6 locations", status="blocked", steps=[
        AutonomousStep(specialist="route", actions=["route"], status="blocked"),
    ])
    scenario.autonomous_runs[previous.id] = previous
    intent = dict(turn_kind="work", resume_pending=True, routing_requested=True, route_candidate_id="triangle_05",
                  route_van_count=2, tasks=[dict(specialist="route", actions=["route"]),
                                           dict(specialist="abm", actions=["simulate_uptake"]),
                                           dict(specialist="results", actions=["inspect"])])
    intent.update(model_updates)
    model = Model(**intent)
    master = MasterAgent(llm=model, specialists=[RoutingAgent(), ABMAgent(), ResultsAgent()])
    operations = Operations(tmp_path)
    store = ScenarioStore(tmp_path / "scenarios")
    supervisor = AutonomousSupervisor(master=master, scenario=scenario, store=store, operations=operations,
                                      jobs=None, registry=master.registry,
                                      behavior_model_resolver=lambda _scenario: operations.model)
    return supervisor, model, operations


@pytest.mark.parametrize("message", [
    REQUEST,
    "Use the fifth option with my two vans. Schedule it, model attendance, and explain who has access.",
    "Please go ahead with that option and show me the outcomes.",
])
@pytest.mark.parametrize("route_task,routing_flag", [(True, True), (True, False), (False, True)])
def test_combined_model_request_selects_routes_and_simulates(tmp_path, monkeypatch, message, route_task, routing_flag):
    supervisor, model, operations = setup(tmp_path, monkeypatch, routing_requested=routing_flag)
    if not route_task:
        # The model's routing_requested flag is itself a structured decision.
        model.intent["tasks"] = model.intent["tasks"][1:]
    supervisor.run(message)
    run = list(supervisor.scenario.autonomous_runs.values())[-1]
    assert run.status == "complete"
    assert supervisor.scenario.selected_candidate_id == "triangle_05"
    assert supervisor.scenario.request.mobile_units == 6
    assert operations.calls == [("route", "triangle_05", 2, 30), ("link", "triangle_05"),
                                ("simulate", "triangle_05", 30)]
    assert [step.specialist for step in run.steps] == ["route", "abm", "results"]


def test_yes_after_restart_keeps_routing_inputs_and_simulation_authorization(tmp_path, monkeypatch):
    supervisor, model, operations = setup(tmp_path, monkeypatch)
    active = supervisor.scenario.add_job(JobRecord(kind="other_work", status="running"))
    supervisor.run(REQUEST)
    assert list(supervisor.scenario.autonomous_runs.values())[-1].status == "blocked"
    assert supervisor.scenario.selected_candidate_id is None
    active.set_status("succeeded")
    supervisor.store.save(supervisor.scenario)
    supervisor.scenario = supervisor.store.load(supervisor.scenario.scenario_id)
    model.intent = dict(turn_kind="work", resume_pending=True)
    supervisor.run("yes")
    assert list(supervisor.scenario.autonomous_runs.values())[-1].status == "complete"
    assert operations.calls == [("route", "triangle_05", 2, 30), ("link", "triangle_05"),
                                ("simulate", "triangle_05", 30)]


def test_successful_model_never_runs_keyword_recovery(tmp_path, monkeypatch):
    import vaxim.deployment.agents as agents
    import vaxim.deployment.agent_intent as agent_intent

    supervisor, _model, operations = setup(tmp_path, monkeypatch)

    def reject(*_args, **_kwargs):
        raise AssertionError("Keyword recovery must only run without the LLM.")

    for module, names in [(agents, ["_fallback_intake", "_fallback_tasks", "_routing_candidate", "_route_van_count"]),
                          (agent_intent, ["_fallback_tasks", "_action_is_explicit"])]:
        for name in names:
            monkeypatch.setattr(module, name, reject)
    supervisor.run(REQUEST)
    assert operations.calls and list(supervisor.scenario.autonomous_runs.values())[-1].status == "complete"


@pytest.mark.parametrize("turn_kind", ["work", "auto", "conversation"])
def test_keywords_cannot_add_operations_to_a_successful_model_decision(turn_kind):
    intent = TurnIntent(turn_kind=turn_kind)
    intent._model_parsed = True
    assert _authorized_actions(intent, REQUEST, Scenario()) == set()


def test_unavailable_model_uses_keyword_recovery_for_combined_request(tmp_path, monkeypatch):
    class Unavailable:
        def structured(self, *_args):
            raise RuntimeError("provider unavailable")

    supervisor, _model, operations = setup(tmp_path, monkeypatch)
    supervisor.master.llm = Unavailable()
    supervisor.run(REQUEST)
    assert list(supervisor.scenario.autonomous_runs.values())[-1].status == "complete"
    assert operations.calls == [("route", "triangle_05", 2, 30), ("link", "triangle_05"),
                                ("simulate", "triangle_05", 30)]


@pytest.mark.parametrize("message", [
    "Do not route it yet; explain why triangle 5 is different from triangle 1.",
    "Don't create a vaccination plan for Hinds County, MS; explain what one would do.",
])
def test_outage_recovery_does_not_authorize_negated_work(message):
    actions = _authorized_actions(TurnIntent(), message, Scenario())
    assert not actions - {"inspect"}


def test_model_van_budget_without_routing_authorization_cannot_start_a_route():
    intent = TurnIntent(turn_kind="work", route_van_count=2)
    intent._model_parsed = True
    assert _authorized_actions(intent, "route my TWO vans please", Scenario()) == set()


def test_outage_refusal_with_van_count_cannot_resume_pending_route(tmp_path, monkeypatch):
    supervisor, _model, operations = setup(tmp_path, monkeypatch)
    supervisor.master.llm = None
    supervisor.run("Don't route triangle 5 with 2 vans yet; explain it first.")
    assert operations.calls == []
    assert len(supervisor.scenario.autonomous_runs) == 1
    assert supervisor.scenario.selected_candidate_id is None


def test_model_resolves_omitted_routing_fields_without_keyword_recovery(tmp_path, monkeypatch):
    supervisor, model, operations = setup(tmp_path, monkeypatch, route_candidate_id=None, route_van_count=None)
    calls = []

    class OmittingModel:
        def structured(self, prompt, schema):
            calls.append(schema)
            if schema is RoutingInputs:
                return schema(route_candidate_id="triangle_05", route_van_count=2)
            return schema(**model.intent)

    supervisor.master.llm = OmittingModel()
    supervisor.run("The fifth option with my two vans, please; schedule and simulate it.")
    assert calls == [TurnIntent, RoutingInputs]
    assert list(supervisor.scenario.autonomous_runs.values())[-1].status == "complete"
    assert operations.calls[0] == ("route", "triangle_05", 2, 30)
    assert operations.calls[-1] == ("simulate", "triangle_05", 30)


def test_failed_argument_resolution_does_not_trigger_keyword_recovery(tmp_path, monkeypatch):
    supervisor, model, _operations = setup(tmp_path, monkeypatch, route_candidate_id=None, route_van_count=None)
    calls = []

    class UnavailableRepair:
        def structured(self, prompt, schema):
            calls.append(schema)
            if schema is RoutingInputs:
                raise RuntimeError("provider unavailable for argument resolution")
            return schema(**model.intent)

    supervisor.master.llm = UnavailableRepair()
    intent = supervisor.master.extract_turn_intent(REQUEST, supervisor.scenario)
    assert calls == [TurnIntent, RoutingInputs]
    assert intent.model_parsed and not intent._provider_failed
    assert intent.route_candidate_id is None and intent.route_van_count is None
