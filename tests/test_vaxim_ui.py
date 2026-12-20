from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from fastapi.testclient import TestClient

from vaxim.deployment.jobs import ManagedJobRunner
from vaxim.deployment.runtime import SpecialistResult
from vaxim.progress import report_progress, report_status, reporting_to
from vaxim.deployment.scenario import Artifact, JobRecord, Scenario, ScenarioStore, UIMessage
from vaxim.deployment.web import UIController, create_app


def wait_until_idle(client: TestClient, timeout: float = 5.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get("/api/state").json()
        if not state["busy"]:
            return state
        time.sleep(0.02)
    raise AssertionError("UI turn did not finish")


def test_scenario_files_without_ui_state_remain_loadable(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps({"scenario_id": "legacy"}), encoding="utf-8")

    scenario = Scenario.model_validate_json(path.read_text(encoding="utf-8"))

    assert scenario.ui.messages == []
    assert scenario.ui.visualizations == {}
    assert scenario.ui.next_event_id == 1


def test_listing_scenarios_does_not_interrupt_or_rewrite_running_jobs(tmp_path: Path) -> None:
    controller = UIController(tmp_path / "scenarios", use_llm=False)
    scenario = controller.scenario
    job = JobRecord(kind="simulate_uptake", status="running")
    scenario.jobs[job.id] = job
    path = controller.store.save(scenario)
    original = path.read_bytes()
    assert controller.scenario_choices()
    assert path.read_bytes() == original
    assert scenario.jobs[job.id].status == "running"


def test_structured_reporting_replaces_terminal_progress_when_active() -> None:
    events: list[tuple[str, int | None, int | None]] = []

    with reporting_to(lambda label, current, total: events.append((label, current, total))):
        assert report_progress("  Assigning agents... ", 4, 10)
        assert report_status("Writing temporal paths...")

    assert events == [
        ("Assigning agents", 4, 10),
        ("Writing temporal paths", None, None),
    ]
    assert report_progress("Outside UI", 1, 2) is False


def test_managed_job_reports_unknown_and_measurable_stages(tmp_path: Path) -> None:
    events: list[tuple[str, int | None, int | None]] = []
    store = ScenarioStore(tmp_path / "scenarios")
    scenario = Scenario()
    runner = ManagedJobRunner(store, max_workers=1, event_sink=lambda *event: events.append(event))

    def work(progress):
        progress("Preparing inputs")
        report_progress("Writing rows", 3, 4)
        return [], "done"

    job = runner.submit(scenario, "test", work)
    runner._futures[job.id].result(timeout=5)

    assert events == [("Preparing inputs", None, None), ("Writing rows", 3, 4)]


def test_cancelling_running_job_stops_later_structured_progress(tmp_path: Path) -> None:
    events: list[tuple[str, int | None, int | None]] = []
    store = ScenarioStore(tmp_path / "scenarios")
    scenario = Scenario()
    runner = ManagedJobRunner(store, max_workers=1, event_sink=lambda *event: events.append(event))
    started, continue_work = threading.Event(), threading.Event()

    def work(progress):
        progress("Starting download")
        started.set()
        assert continue_work.wait(timeout=5)
        # Download and generation loops report through this path rather than
        # the coarse callback above.
        report_progress("Downloading population data", 4, 4)
        return [], "should not complete"

    job = runner.submit(scenario, "test", work)
    assert started.wait(timeout=5)
    runner.cancel(scenario, job.id)
    continue_work.set()
    runner._futures[job.id].result(timeout=5)

    assert scenario.jobs[job.id].status == "cancelled"
    assert ("Downloading population data", 4, 4) not in events


def test_local_api_runs_terminal_turn_and_restores_it(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    controller = UIController(scenarios, use_llm=False)
    with TestClient(create_app(controller=controller)) as client:
        response = client.post("/api/messages", json={"message": '/new city="Hinds County" state=MS'})
        assert response.status_code == 202
        state = wait_until_idle(client)

    assert [message["role"] for message in state["messages"]] == ["user", "assistant"]
    assert state["messages"][-1]["text"] == "Started a new Vaxim scenario. What would you like to plan?"
    restored = UIController(scenarios, use_llm=False)
    assert restored.scenario.scenario_id == state["scenario_id"]
    assert restored.scenario.ui.messages[-1].role == "assistant"


def test_ambiguous_geography_question_is_visible_in_browser_chat(tmp_path: Path) -> None:
    class Checker:
        def ambiguous_location(self, city: str, state: str) -> bool:
            return (city, state) == ("Riverside", "CA")

        def validate_location(self, *_args) -> bool:
            return True

        def vaccine_fact(self, _disease: str):
            raise AssertionError("Population work does not require a disease")

    class Data:
        name = "data"

        def handle(self, _message: str, scenario: Scenario, **_kwargs):
            artifact = scenario.add_artifact(Artifact(
                kind="synthetic_population", producer="test",
                summary={"county": scenario.request.city, "state": scenario.request.state},
            ))
            return SpecialistResult(summary="Population is ready.", artifact_ids=[artifact.id])

    controller = UIController(tmp_path / "scenarios", use_llm=False)
    controller.terminal.master.specialists[0].checker = Checker()
    controller.terminal.master.specialists[2] = Data()
    with TestClient(create_app(controller=controller)) as client:
        assert client.post("/api/messages", json={"message": "create a vax plan for riverside, ca"}).status_code == 202
        state = wait_until_idle(client)
        assert "Riverside County, CA" in state["messages"][-1]["text"]
        assert "city of Riverside, CA" in state["messages"][-1]["text"]
        class ClarificationLLM:
            def structured(self, _prompt, schema):
                return schema(turn_kind="work", resume_pending=True, geography_scope="county",
                              city="Riverside County", state="CA")
        controller.terminal.master.llm = ClarificationLLM()
        assert client.post("/api/messages", json={"message": "riverside county, california"}).status_code == 202
        state = wait_until_idle(client)

    assert "Population is ready" in state["messages"][-1]["text"]
    assert controller.scenario.request.city == "Riverside County"
    assert state["messages"][-1]["role"] == "assistant"


def test_scenario_switch_preserves_event_cursor_and_does_not_leak_message(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    controller = UIController(scenarios, use_llm=False)
    original_id = controller.scenario.scenario_id
    with TestClient(create_app(controller=controller)) as client:
        assert client.post("/api/messages", json={"message": "/status"}).status_code == 202
        first = wait_until_idle(client)
        first_event_id = max(event["id"] for event in first["events"])

        assert client.post("/api/messages", json={"message": "/new"}).status_code == 202
        second = wait_until_idle(client)

    assert second["scenario_id"] != original_id
    assert min(event["id"] for event in second["events"]) > first_event_id
    original = ScenarioStore(scenarios).load(original_id)
    assert all(message.text != "/new" for message in original.ui.messages)


def test_saved_scenarios_are_listed_and_can_be_selected_from_the_ui_api(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    controller = UIController(scenarios, use_llm=False)
    first_id = controller.scenario.scenario_id
    controller.scenario.request.city = "Hinds County"
    controller.scenario.request.state = "MS"
    controller._persist()

    with TestClient(create_app(controller=controller)) as client:
        created = client.post("/api/scenarios")
        assert created.status_code == 201
        state = created.json()
        assert state["scenarios"][0]["label"] == "New scenario"
        assert any(item["label"] == "Hinds County, MS Vaccination Plan" for item in state["scenarios"])

        selected = client.post("/api/scenarios/select", json={"scenario_id": first_id})

    assert selected.status_code == 200
    assert selected.json()["scenario_id"] == first_id


def test_active_scenario_can_be_deleted_and_replaced_with_a_blank_one(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    controller = UIController(scenarios, use_llm=False)
    deleted_id = controller.scenario.scenario_id

    with TestClient(create_app(controller=controller)) as client:
        response = client.post("/api/scenarios/delete", json={"scenario_id": deleted_id})

    assert response.status_code == 200
    state = response.json()
    assert state["scenario_id"] != deleted_id
    assert not (scenarios / f"{deleted_id}.json").exists()
    assert len(state["scenarios"]) == 1


def test_cancel_endpoint_cancels_active_managed_job(tmp_path: Path) -> None:
    controller = UIController(tmp_path / "scenarios", use_llm=False)
    job = controller.scenario.add_job(JobRecord(kind="generate_population"))
    job.set_status("running", message="Generating")
    controller.store.save(controller.scenario)
    client = TestClient(create_app(controller=controller))

    response = client.post("/api/cancel")

    assert response.status_code == 200
    assert controller.scenario.jobs[job.id].status == "cancelled"


def test_progress_events_reset_by_label_and_metadata_is_suppressed(tmp_path: Path) -> None:
    controller = UIController(tmp_path / "scenarios", use_llm=False)
    controller.active_turn_id = "turn"

    controller._job_event("Running batched Dijkstra", 5, 10)
    controller._job_event("Writing temporal paths", 1, 4)
    controller._job_event("graph edges:516", None, None)

    events = controller.scenario.ui.events
    assert [(event.label, event.percent) for event in events] == [
        ("Running batched Dijkstra", 50),
        ("Writing temporal paths", 25),
    ]


def test_post_action_reason_is_plain_chat_without_work_details(tmp_path: Path) -> None:
    controller = UIController(tmp_path / "scenarios", use_llm=False)
    controller.active_turn_id = "turn"

    controller._progress_reason("The route action finished with a partial schedule.")

    message = controller.scenario.ui.messages[-1]
    assert message.role == "assistant"
    assert message.presentation == "progress"
    assert controller.scenario.ui.events[-1].kind == "chat"


def test_completed_turn_moves_progress_checks_under_its_final_response(tmp_path: Path) -> None:
    controller = UIController(tmp_path / "scenarios", use_llm=False)
    controller.active_turn_id = "turn"
    controller._progress_reason("The route action finished.")
    controller._progress_reason("The ABM action finished.")

    controller._finish_response("Synthetic ranking ready.", "turn", 12.0)

    assert [message.presentation for message in controller.scenario.ui.messages] == ["response"]
    final = controller.scenario.ui.messages[-1]
    assert final.text == "Synthetic ranking ready."
    assert final.progress_checks == ["The route action finished.", "The ABM action finished."]


def test_loading_completed_turn_compacts_legacy_progress_messages(tmp_path: Path) -> None:
    controller = UIController(tmp_path / "scenarios", use_llm=False)
    scenario = controller.scenario
    scenario.ui.messages.extend([
        UIMessage(role="user", text="Run it", turn_id="turn"),
        UIMessage(role="assistant", text="The route action finished.", turn_id="turn", presentation="progress"),
        UIMessage(role="assistant", text="Done.", turn_id="turn"),
    ])

    controller._collapse_completed_progress_messages()

    assert [message.text for message in scenario.ui.messages] == ["Run it", "Done."]
    assert scenario.ui.messages[-1].progress_checks == ["The route action finished."]


def test_state_rehydrates_the_latest_live_stage_after_an_event_reconnect(tmp_path: Path) -> None:
    controller = UIController(tmp_path / "scenarios", use_llm=False)
    assert controller.turn_lock.acquire(blocking=False)
    try:
        controller.active_turn_id = "turn"
        controller._status("Selecting agent")
        controller._job_event("Downloading Overture building inventory", None, None)
        payload = controller.state_payload()
    finally:
        controller.turn_lock.release()

    assert payload["busy"] is True
    assert payload["live_event"] == {
        "id": 2,
        "turn_id": "turn",
        "kind": "status",
        "label": "Downloading Overture building inventory",
        "text": "",
        "percent": None,
        "visualization": None,
        "created_at": payload["live_event"]["created_at"],
    }


def test_registered_visualizations_are_served_but_traversal_is_blocked(tmp_path: Path) -> None:
    scenarios = tmp_path / "scenarios"
    visual_root = tmp_path / "visual"
    visual_root.mkdir()
    map_path = visual_root / "population.html"
    map_path.write_text("<h1>Population</h1>", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("private", encoding="utf-8")
    controller = UIController(scenarios, use_llm=False)
    artifact = controller.scenario.add_artifact(Artifact(
        kind="synthetic_population",
        producer="test",
        paths={"map": str(map_path)},
    ))
    controller.store.save(controller.scenario)
    controller._sync_visualizations(publish=False)
    client = TestClient(create_app(controller=controller))

    response = client.get("/visualizations/population/population.html")

    assert response.status_code == 200
    assert "Population" in response.text
    assert response.headers["cache-control"] == "no-store"
    assert client.get("/visualizations/population/../secret.txt").status_code in {403, 404}
    assert controller.scenario.ui.visualizations["population"].artifact_id == artifact.id


def test_all_six_visualization_slots_are_discovered(tmp_path: Path) -> None:
    controller = UIController(tmp_path / "scenarios", use_llm=False)
    paths = {}
    for name in ("population.html", "candidates.html", "routes.html", "vaccination_uptake_map.html", "integrated_animation.html"):
        path = tmp_path / name
        path.write_text("<!doctype html>", encoding="utf-8")
        paths[name] = str(path)
    scenario = controller.scenario
    scenario.add_artifact(Artifact(kind="synthetic_population", producer="test", paths={"map": paths["population.html"]}))
    scenario.add_artifact(Artifact(kind="candidate_map", producer="test", paths={"html": paths["candidates.html"]}))
    scenario.add_artifact(Artifact(kind="route_plan", producer="test", paths={"map": paths["routes.html"]}))
    scenario.add_artifact(Artifact(kind="uptake_simulation", producer="test", paths={
        "map": paths["vaccination_uptake_map.html"],
        "mobility_map": paths["integrated_animation.html"],
    }))

    controller._sync_visualizations(publish=False)

    assert list(controller.scenario.ui.visualizations) == [
        "population", "candidates", "routes", "animation", "uptake", "abm",
    ]
    assert controller.scenario.ui.visualizations["routes"].mode == "map"
    assert controller.scenario.ui.visualizations["animation"].mode == "animation"
    assert controller.scenario.ui.active_visualization == "abm"


def test_frontend_contains_requested_interaction_and_visual_contracts() -> None:
    root = Path(__file__).parents[1] / "vaxim" / "deployment" / "ui"
    page = (root / "index.html").read_text(encoding="utf-8")
    styles = (root / "styles.css").read_text(encoding="utf-8")
    script = (root / "app.js").read_text(encoding="utf-8")

    assert "#0d141f" in styles
    assert "#8660a9" in styles
    assert "#1f2a37" in styles
    assert "prefers-reduced-motion" in styles
    assert "visualization-rail" in page
    assert "event.key === 'Enter'" in script
    assert "Worked for" in script
    assert "new URLSearchParams({embed: 'workspace'})" in script
    assert "parameters.set('scenario', state.scenario_id)" in script
    assert "parameters.set('artifact', visualization.artifact_id)" in script
    assert "parameters.set('mode', visualization.mode)" in script
    assert "frame.dataset.visualizationUrl !== nextUrl" in script
    assert "let selectedVisualizationKey = null;" in script
    assert "selectedVisualizationKey = key;" in script
    assert "const retainedKey = visualizations.some(item => item.key === selectedVisualizationKey)" in script
    assert "message.progress_checks" in script
    assert "scenario-menu-button" in page
    assert "scenario-menu" in styles
    assert "/api/scenarios/select" in script
    assert "/api/scenarios/delete" in script
    assert "scenario-delete" in styles
    assert "status-line" in page
    assert "status-shimmer" in styles
    assert "conic-gradient(from var(--progress-angle" in styles
    assert "#a579cc 0deg" in styles
    assert "#a579cc 360deg" in styles
    assert "rgba(134,96,169,.08) 90deg" in styles
    assert "rgba(134,96,169,.08) 270deg" in styles
    assert "@property --progress-angle" in styles
    assert "animation: border-orbit 2.6s linear infinite" in styles
    assert "@keyframes border-orbit" in styles
    assert "25% { --progress-angle: 90deg; }" in styles
    assert "50% { --progress-angle: 180deg; }" in styles
    assert "75% { --progress-angle: 270deg; }" in styles
    assert 'id="message-history"' in page
    assert "messageHistory.replaceChildren" in script
    assert "messageHistory.append(messageElement(temporary));" in script
    assert "conversation.insertBefore(messageElement(temporary), liveWork);" not in script
    assert "conversation.replaceChildren" not in script
    assert "/assets/app.js?v=20261031-markdown-tables" in page
    assert "statusLine.textContent = label;" in script
    assert "progressCard.hidden = true;" in script
    assert "waiting-cursor" in page
    assert "waitingCursor.hidden = true" in script
    assert "next.live_event" in script
    assert "stopEvents();" in script
    assert "const scenarioChanged = next.scenario_id !== state?.scenario_id;" in script
    assert "scenarioId !== state?.scenario_id" in script
