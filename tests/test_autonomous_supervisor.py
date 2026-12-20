from __future__ import annotations

from pathlib import Path

import pytest

from vaxim.deployment.agents import DataAgent, MasterAgent, ValidationAgent
from vaxim.deployment.runtime import ScenarioToolRegistry, SpecialistResult
from vaxim.deployment.scenario import Artifact, JobRecord, PlacementCandidate, Scenario, ScenarioStore
from vaxim.deployment.supervisor import AutonomousSupervisor


class _IntentLLM:
    def __init__(self, tasks: list[dict], **facts) -> None:
        self.tasks = tasks
        self.facts = facts

    def structured(self, _prompt: str, schema: type):
        return schema(turn_kind="work", tasks=self.tasks, **self.facts)


class _ClarificationLLM:
    def __init__(self, city, state, scope):
        self.city, self.state, self.scope = city, state, scope

    def structured(self, _prompt, schema):
        return schema(turn_kind="work", resume_pending=True, geography_scope=self.scope,
                      city=self.city, state=self.state)


class _Validation:
    name = "validation"

    def matches(self, _message: str, _scenario: Scenario) -> bool:
        return True

    def handle(self, *_args, **_kwargs) -> SpecialistResult:
        return SpecialistResult(summary="Study location is valid.")


class _Data:
    name = "data"

    def __init__(self, *, corrupt_first: bool = False) -> None:
        self.calls = 0
        self.corrupt_first = corrupt_first

    def handle(self, _message: str, scenario: Scenario, **_kwargs) -> SpecialistResult:
        self.calls += 1
        county = "Riverside City" if self.corrupt_first and self.calls == 1 else "Hinds County"
        artifact = scenario.add_artifact(Artifact(
            kind="synthetic_population", producer="test", summary={"county": county, "state": "MS"},
        ))
        return SpecialistResult(summary="Population output recorded.", artifact_ids=[artifact.id])


class _Generic:
    def __init__(self, name: str) -> None:
        self.name = name
        self.tasks = []

    def handle(self, _message: str, _scenario: Scenario, *, task=None, **_kwargs) -> SpecialistResult:
        self.tasks.append(task)
        return SpecialistResult(summary=f"{self.name} completed")


def _supervisor(tmp_path: Path, tasks: list[dict], data: _Data, notes: list[str], *, specialists=None, final_response=None, intent_facts=None) -> tuple[AutonomousSupervisor, Scenario]:
    scenario = Scenario()
    scenario.update_request(city="Hinds County", state="MS")
    store = ScenarioStore(tmp_path / "scenarios")
    master = MasterAgent(specialists=specialists or [_Validation(), data], llm=_IntentLLM(tasks, **(intent_facts or {})))
    return AutonomousSupervisor(
        master=master, scenario=scenario, store=store, operations=None, jobs=None,
        registry=master.registry, progress_note=notes.append, final_response=final_response,
    ), scenario


def test_supervisor_defers_remaining_work_at_five_checked_actions(tmp_path: Path) -> None:
    tasks = [
        {"specialist": "research", "intent": "research", "actions": ["research"]},
        {"specialist": "data", "intent": "data", "actions": ["prepare_population", "prepare_mobility"]},
        {"specialist": "optimize", "intent": "optimize", "actions": ["optimize"]},
        {"specialist": "route", "intent": "route", "actions": ["select_candidate", "route"]},
        {"specialist": "abm", "intent": "simulate", "actions": ["simulate_uptake"]},
        {"specialist": "results", "intent": "inspect", "actions": ["inspect"]},
    ]
    notes: list[str] = []
    specialists = [_Validation(), *[_Generic(name) for name in ("research", "data", "optimize", "route", "abm", "results")]]
    supervisor, scenario = _supervisor(tmp_path, tasks, _Data(), notes, specialists=specialists)
    scenario.update_request(mobile_units=6, site_flexibility="all_eligible", planning_emphasis="coverage")
    scenario.candidates["triangle_05"] = PlacementCandidate(id="triangle_05", source="triangle", title="test")
    scenario.selected_candidate_id = "triangle_05"

    supervisor.run("build the requested population work")

    run = next(iter(scenario.autonomous_runs.values()))
    assert run.status == "deferred"
    assert run.cycles_used == 5
    assert any(step.status == "deferred" for step in run.steps)
    assert any("five checked actions" in note for note in notes)


def test_supervisor_retries_one_geographically_corrupt_output(tmp_path: Path) -> None:
    notes: list[str] = []
    data = _Data(corrupt_first=True)
    supervisor, scenario = _supervisor(
        tmp_path,
        [{"specialist": "data", "intent": "build", "actions": ["prepare_population"]}],
        data,
        notes,
    )

    supervisor.run("build a population for Hinds County, MS")

    run = next(iter(scenario.autonomous_runs.values()))
    assert run.status == "complete"
    assert data.calls == 2
    assert run.steps[-1].retry_count == 1
    assert all(artifact.summary.get("county") != "Riverside City" for artifact in scenario.artifacts.values())
    assert any("retrying once" in note for note in notes)


def test_completed_work_keeps_next_step_if_custom_final_response_fails(tmp_path: Path) -> None:
    def broken_response(_message: str, _scenario: Scenario) -> str:
        raise RuntimeError("presentation unavailable")

    supervisor, scenario = _supervisor(
        tmp_path, [{"specialist": "data", "actions": ["prepare_population"]}], _Data(), [], final_response=broken_response,
    )

    response = supervisor.run("build a population for Hinds County, MS")

    run = list(scenario.autonomous_runs.values())[-1]
    assert run.status == "complete"
    assert "Population output recorded" in response
    assert "Next step:" in response
    assert run.next_step in response


def test_route_simulate_rank_uses_explicit_actions_and_reasons_after_actions(tmp_path: Path) -> None:
    notes: list[str] = []
    route, abm, results = _Generic("route"), _Generic("abm"), _Generic("results")
    tasks = [
        {"specialist": "data", "intent": "select triangle_05", "actions": []},
        {"specialist": "route", "intent": "route", "actions": ["route"]},
        {"specialist": "abm", "intent": "simulate", "actions": ["simulate_uptake"]},
        {"specialist": "results", "intent": "rank", "actions": ["inspect"]},
    ]
    supervisor, scenario = _supervisor(
        tmp_path, tasks, _Data(), notes,
        specialists=[_Validation(), route, abm, results],
        final_response=lambda _message, _scenario: "Synthetic popularity ranking ready.",
        intent_facts={"route_candidate_id": "triangle_05", "route_van_count": 2},
    )
    scenario.update_request(city="Riverside County", state="CA", mobile_units=6)
    scenario.candidates["triangle_05"] = PlacementCandidate(
        id="triangle_05", source="triangle", title="triangle 5",
    )

    response = supervisor.run(
        "I choose triangle 5. Go ahead and route for 30 days and 2 vans, and simulate, then rank the popularity of each site."
    )

    run = next(iter(scenario.autonomous_runs.values()))
    assert [step.specialist for step in run.steps] == ["validation", "route", "abm", "results"]
    assert route.tasks[0].actions == ["select_candidate", "route"]
    assert scenario.request.mobile_units == 6
    assert response.startswith("Synthetic popularity ranking ready.")
    assert "Next step:" in response
    assert "candidate or site" in response
    assert run.next_step in response
    assert all(note.startswith("The ") for note in notes)
    assert any("route completed" in note for note in notes)
    assert all("starting checked action" not in note.casefold() for note in notes)


def test_ambiguous_riverside_pauses_then_resumes_population_on_county_answer(tmp_path: Path) -> None:
    class Checker:
        def ambiguous_location(self, city: str, state: str) -> bool:
            return (city, state) == ("Riverside", "CA")

        def validate_location(self, city: str, state: str) -> bool:
            return (city, state) == ("Riverside County", "CA")

        def vaccine_fact(self, _disease: str):
            raise AssertionError("A disease is not needed for population preparation")

    class Data:
        name = "data"

        def __init__(self) -> None:
            self.calls = 0

        def handle(self, _message: str, scenario: Scenario, **_kwargs) -> SpecialistResult:
            self.calls += 1
            artifact = scenario.add_artifact(Artifact(
                kind="synthetic_population", producer="test",
                summary={"county": scenario.request.city, "state": scenario.request.state},
            ))
            return SpecialistResult(summary="Population is ready.", artifact_ids=[artifact.id])

    scenario = Scenario()
    store = ScenarioStore(tmp_path / "scenarios")
    data = Data()
    master = MasterAgent(specialists=[ValidationAgent(checker=Checker()), data], llm=None)
    supervisor = AutonomousSupervisor(
        master=master, scenario=scenario, store=store, operations=None, jobs=None,
        registry=master.registry,
    )

    first = supervisor.run("create a vax plan for riverside, ca")
    assert data.calls == 0
    assert "Riverside County, CA" in first
    assert "city of Riverside, CA" in first
    assert scenario.request.outbreak is None
    assert list(scenario.autonomous_runs.values())[-1].steps[0].specialist == "validation"

    master.llm = _ClarificationLLM("Riverside County", "CA", "county")
    second = supervisor.run("riverside county, california")
    assert data.calls == 1
    assert scenario.request.city == "Riverside County"
    assert "Population is ready" in second
    assert list(scenario.autonomous_runs.values())[-1].status == "complete"


def test_location_clarification_then_cache_hit_reports_next_step(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1")

    class Checker:
        def validate_location(self, city: str, state: str) -> bool:
            return (city, state) == ("Hinds County", "MS")

        def ambiguous_location(self, _city: str, _state: str) -> bool:
            return False

        def vaccine_fact(self, _disease: str):
            raise AssertionError("No disease was specified")

    class Operations:
        def queue_data_preparation(self, *_args, **_kwargs):
            raise AssertionError("A compatible cached population should be reused")

    store = ScenarioStore(tmp_path / "scenarios")
    csv = tmp_path / "population.csv"
    csv.write_text("agent_id,county,state,home_latitude,home_longitude\n1,Hinds County,MS,32,-90\n", encoding="utf-8")
    source = Scenario()
    source.update_request(city="Hinds County", state="MS")
    source.add_artifact(Artifact(
        kind="synthetic_population", producer="DataAgent", paths={"csv": str(csv)},
        summary={"county": "Hinds County", "state": "MS"},
    ))
    store.save(source)
    scenario = Scenario()
    checker = Checker()
    registry = ScenarioToolRegistry(checker=checker)
    master = MasterAgent(
        specialists=[ValidationAgent(checker=checker), DataAgent()], llm=None, registry=registry,
    )
    supervisor = AutonomousSupervisor(
        master=master, scenario=scenario, store=store, operations=Operations(), jobs=None,
        registry=registry,
    )

    first = supervisor.run("create a vax plan for hinds, ms pls")
    assert "Which U.S. county or city and state" in first

    master.llm = _ClarificationLLM("Hinds County", "MS", "county")
    second = supervisor.run("hinds county, mississippi?")
    assert "Reused the synthetic population" in second
    assert "Next step:" in second
    assert "number or range of vans" in second
    assert list(scenario.autonomous_runs.values())[-1].next_step in second


def test_missing_location_stops_with_question_before_data(tmp_path: Path) -> None:
    class Data:
        name = "data"

        def handle(self, *_args, **_kwargs) -> SpecialistResult:
            raise AssertionError("Data must wait for validation")

    scenario = Scenario()
    store = ScenarioStore(tmp_path / "scenarios")
    master = MasterAgent(specialists=[ValidationAgent(), Data()], llm=None)
    supervisor = AutonomousSupervisor(
        master=master, scenario=scenario, store=store, operations=None, jobs=None,
        registry=master.registry,
    )

    response = supervisor.run("create a vax plan")
    run = list(scenario.autonomous_runs.values())[-1]
    assert run.status == "blocked"
    assert run.steps[0].specialist == "validation"
    assert run.steps[1].status == "queued"
    assert "Which U.S. county or city and state" in response


def test_failed_action_asks_for_a_specific_retry_decision(tmp_path: Path) -> None:
    class FailedData:
        name = "data"

        def handle(self, *_args, **_kwargs) -> SpecialistResult:
            return SpecialistResult(summary="Population failed.", blockers=["The population job failed."])

    scenario = Scenario()
    scenario.update_request(city="Hinds County", state="MS")
    scenario.add_artifact(Artifact(
        kind="study_validation", producer="test",
        summary={"location": {"name": "Hinds County, MS", "valid": True}, "disease": {"disease": ""}},
    ))
    store = ScenarioStore(tmp_path / "scenarios")
    master = MasterAgent(specialists=[FailedData()], llm=None)
    supervisor = AutonomousSupervisor(
        master=master, scenario=scenario, store=store, operations=None, jobs=None,
        registry=master.registry,
    )

    response = supervisor.run("build a population for Hinds County, MS")
    assert "Should I retry population preparation for Hinds County, MS" in response
    assert list(scenario.autonomous_runs.values())[-1].next_step in response


def test_worker_that_exits_without_job_status_is_marked_interrupted(tmp_path: Path) -> None:
    supervisor, scenario = _supervisor(tmp_path, [], _Data(), [])
    job = scenario.add_job(JobRecord(kind="build_synthetic_population"))
    job.set_status("running")

    class FinishedFuture:
        def done(self) -> bool:
            return True

    class Jobs:
        _futures = {job.id: FinishedFuture()}

    supervisor.jobs = Jobs()
    finished = supervisor._wait_for_job(job.id)

    assert finished.status == "interrupted"
    assert "worker exited" in finished.message


def test_job_without_progress_is_cancelled_after_idle_limit(tmp_path: Path, monkeypatch) -> None:
    supervisor, scenario = _supervisor(tmp_path, [], _Data(), [])
    job = scenario.add_job(JobRecord(kind="build_synthetic_population"))
    job.set_status("running")
    cancelled: list[str] = []

    class Jobs:
        _futures = {}

        def cancel(self, _scenario: Scenario, job_id: str) -> None:
            cancelled.append(job_id)
            job.set_status("cancelled")

    ticks = [0]

    def clock() -> int:
        ticks[0] += 3601
        return ticks[0]

    supervisor.jobs = Jobs()
    monkeypatch.setattr("vaxim.deployment.supervisor.time.monotonic", clock)
    finished = supervisor._wait_for_job(job.id)

    assert cancelled == [job.id]
    assert finished.status == "cancelled"
    assert "without reported progress" in supervisor._job_failure_reason(finished)


@pytest.mark.parametrize("cache_enabled, saved_population, expected_queue, prior_outbreak", [
    (False, False, True, None),
    (False, True, True, None),
    (True, False, True, None),
    (True, True, False, None),
    (False, False, True, "hiv"),
    (True, True, False, "hiv"),
])
def test_plan_request_starts_population_or_uses_env_cache(
    tmp_path: Path, monkeypatch, cache_enabled: bool, saved_population: bool,
    expected_queue: bool, prior_outbreak: str | None,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VAXIM_DEMO_CACHE", "1" if cache_enabled else "0")

    class Checker:
        def validate_location(self, city: str, state: str) -> bool:
            return (city, state) == ("Hinds County", "MS")

        def ambiguous_location(self, _city: str, _state: str) -> bool:
            return False

        def vaccine_fact(self, disease: str):
            assert disease == "hiv"
            return {"disease": "hiv", "infectious": True, "has_vaccine": False}

    class Operations:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []

        def queue_data_preparation(self, scenario: Scenario, *, county: str, state: str) -> JobRecord:
            self.calls.append((county, state))
            artifact = scenario.add_artifact(Artifact(
                kind="synthetic_population", producer="DataAgent",
                summary={"county": county, "state": state},
            ))
            job = scenario.add_job(JobRecord(kind="build_synthetic_population"))
            job.artifact_ids = [artifact.id]
            job.set_status("succeeded", message="Generated the population.")
            return job

    store = ScenarioStore(tmp_path / "scenarios")
    if saved_population:
        csv = tmp_path / "population.csv"
        csv.write_text("agent_id,county,state,home_latitude,home_longitude\n1,Hinds County,MS,32,-90\n", encoding="utf-8")
        source = Scenario()
        source.update_request(city="Hinds County", state="MS")
        source.add_artifact(Artifact(
            kind="synthetic_population", producer="DataAgent", paths={"csv": str(csv)},
            summary={"county": "Hinds County", "state": "MS"},
        ))
        store.save(source)
    scenario = Scenario()
    if prior_outbreak:
        scenario.update_request(city="Hinds County", state="MS", outbreak=prior_outbreak)
    checker = Checker()
    operations = Operations()
    registry = ScenarioToolRegistry(checker=checker)
    master = MasterAgent(
        specialists=[ValidationAgent(checker=checker), DataAgent()], llm=None, registry=registry,
    )
    supervisor = AutonomousSupervisor(
        master=master, scenario=scenario, store=store, operations=operations, jobs=None,
        registry=registry,
    )

    response = supervisor.run("create a vax plan for Hinds County, MS")

    assert scenario.request.city == "Hinds County"
    assert scenario.request.state == "MS"
    assert scenario.request.outbreak == prior_outbreak
    assert list(scenario.autonomous_runs.values())[-1].status == "complete"
    assert operations.calls == ([('Hinds County', 'MS')] if expected_queue else [])
    assert ("Reused the synthetic population" in response) is not expected_queue
    assert "Next step:" in response
    assert "number or range of vans" in response
    assert list(scenario.autonomous_runs.values())[-1].next_step in response
    assert len([artifact for artifact in scenario.artifacts.values()
                if artifact.kind == "synthetic_population"]) == 1
