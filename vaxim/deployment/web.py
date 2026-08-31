"""Local unified map-and-chat browser interface for Vaxim."""

from __future__ import annotations

import asyncio
import json
import mimetypes
import re
import threading
import time
import webbrowser
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .agents import MasterAgent
from .gemini import GeminiLLM
from .scenario import Scenario, ScenarioStore, UIEvent, UIMessage, UIVisualization
from .terminal import MasterTerminal


UI_ROOT = Path(__file__).with_name("ui")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
VISUALIZATION_ORDER = ("population", "candidates", "routes", "animation", "uptake", "abm")
VISUALIZATION_LABELS = {
    "population": "Population",
    "candidates": "Candidates",
    "routes": "Routes",
    "animation": "Animation",
    "uptake": "Uptake",
    "abm": "ABM",
}
JOB_LABELS = {
    "build_synthetic_population": "Population generation",
    "generate_population": "Population generation",
    "generate_mobility": "Mobility preparation",
    "mobility_and_triangle_frontier": "Candidate optimization",
    "triangle_frontier": "Candidate optimization",
    "route_selected_triangle": "Route planning",
    "route_selected_candidate": "Route planning",
    "train_vaccination_behavior": "Behavior model training",
    "simulate_uptake": "ABM simulation",
}
STATUS_LABELS = {
    "Downloading raw population-generation inputs into data/web": "Downloading population data",
    "Generating the synthetic population": "Generating synthetic population",
    "Rendering the interactive population map": "Rendering population map",
    "Opening the interactive population map": "Preparing population map",
    "Preparing weekly mobility inputs for a representative 10,000-agent sample": "Preparing mobility inputs",
    "Generating seven-day trip chains": "Generating weekly mobility",
    "Running the ten-profile placement triangle": "Optimizing candidate locations",
    "Downloading the default healthcare depot inventory": "Downloading healthcare locations",
    "Downloading or reusing the county road graph": "Preparing road network",
    "Calculating road travel times and scheduling vans": "Scheduling vaccination routes",
    "Rendering the interactive route map": "Rendering route map",
    "Starting synthetic ABM uptake simulation": "Starting ABM simulation",
    "Rendering the uptake flow map": "Rendering uptake map",
    "Opening the uptake and integrated SEIRD maps": "Preparing uptake and ABM maps",
}


class MessageRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)


class ScenarioSelectionRequest(BaseModel):
    scenario_id: str = Field(min_length=1, max_length=128)


class EventBroker:
    """Condition-backed event notification usable from worker threads."""

    def __init__(self) -> None:
        self.condition = threading.Condition()

    def notify(self) -> None:
        with self.condition:
            self.condition.notify_all()

    def wait(self, timeout: float = 15.0) -> None:
        with self.condition:
            self.condition.wait(timeout=timeout)


class UIController:
    """Adapt the established terminal workflow to durable browser turns."""

    def __init__(self, scenarios_dir: str | Path = ".vaxim/scenarios", *, use_llm: bool = True) -> None:
        self.store = ScenarioStore(scenarios_dir)
        self.pointer_path = Path(scenarios_dir).parent / "ui_state.json"
        self.state_lock = threading.RLock()
        self.turn_lock = threading.Lock()
        self.broker = EventBroker()
        self.active_turn_id: str | None = None
        self.active_processes: list[str] = []
        self._last_progress: tuple[str, int] | None = None

        llm = GeminiLLM(fallback_callback=self._fallback) if use_llm else None
        master = MasterAgent(llm=llm, status_callback=self._status)
        self.terminal = MasterTerminal(
            self.store,
            master=master,
            use_llm=False,
            open_visualizations=False,
            job_event_sink=self._job_event,
        )
        self.terminal.scenario = self._restore_scenario()
        self._sync_visualizations(publish=False)

    @staticmethod
    def _route_then_uptake_requested(message: str, job_kind: str) -> bool:
        """Whether one user turn explicitly asks for the route-to-ABM sequence."""

        return (
            job_kind in {"route_selected_triangle", "route_selected_candidate"}
            and bool(re.search(r"\b(routes?|routing|schedule)\b", message, re.I))
            and bool(re.search(r"\b(?:uptake|abm|simulation|animation)\b", message, re.I))
        )

    @property
    def scenario(self) -> Scenario:
        assert self.terminal.scenario is not None
        return self.terminal.scenario

    def _restore_scenario(self) -> Scenario:
        scenario_id = None
        try:
            scenario_id = json.loads(self.pointer_path.read_text(encoding="utf-8")).get("scenario_id")
        except (OSError, ValueError, AttributeError):
            pass
        if scenario_id:
            try:
                return self.store.load(str(scenario_id))
            except (OSError, ValueError):
                pass
        candidates = sorted(self.store.directory.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        for path in candidates:
            try:
                return self.store.load(path.stem)
            except (OSError, ValueError):
                continue
        scenario = Scenario()
        self.store.save(scenario)
        self._write_pointer(scenario.scenario_id)
        return scenario

    def _write_pointer(self, scenario_id: str) -> None:
        self.pointer_path.parent.mkdir(parents=True, exist_ok=True)
        self.pointer_path.write_text(json.dumps({"scenario_id": scenario_id}, indent=2), encoding="utf-8")

    def _persist(self) -> None:
        self.store.save(self.scenario)
        self._write_pointer(self.scenario.scenario_id)

    @staticmethod
    def _clean_label(label: str) -> str:
        label = STATUS_LABELS.get(label, label)
        return " ".join(label.strip().rstrip(".").split())

    def _remember_process(self, label: str) -> None:
        if label and label not in self.active_processes:
            self.active_processes.append(label)

    def _publish(
        self,
        kind: str,
        *,
        label: str = "",
        text: str = "",
        percent: int | None = None,
        visualization: str | None = None,
    ) -> UIEvent | None:
        with self.state_lock:
            turn_id = self.active_turn_id or "system"
            label = self._clean_label(label)
            if label and re.search(r"\b(?:seed|graph\s+edges?|node\s+count|records?)\s*[:=]\s*[\d,]+", label, re.I):
                return None
            if kind in {"status", "job", "progress"}:
                self._remember_process(label)
            if kind == "progress" and percent is not None:
                marker = (label, percent)
                if marker == self._last_progress:
                    return None
                self._last_progress = marker
            state = self.scenario.ui
            event = UIEvent(
                id=state.next_event_id,
                turn_id=turn_id,
                kind=kind,
                label=label,
                text=text,
                percent=percent,
                visualization=visualization,
            )
            state.next_event_id += 1
            state.events.append(event)
            state.events = state.events[-400:]
            self._persist()
        self.broker.notify()
        return event

    def _status(self, text: str) -> None:
        self._publish("status", label=text)

    def _fallback(self, text: str) -> None:
        self._publish("fallback", text=text)

    def _job_event(self, label: str, current: int | None, total: int | None) -> None:
        label = self._clean_label(label)
        if current is None or total is None or total <= 0:
            self._publish("status", label=label)
            return
        percent = max(0, min(100, round(current * 100 / total)))
        self._publish("progress", label=label, percent=percent)

    def state_payload(self) -> dict:
        with self.state_lock:
            busy = self.turn_lock.locked()
            live_event = next(
                (
                    event
                    for event in reversed(self.scenario.ui.events)
                    if event.kind in {"status", "progress"}
                ),
                None,
            ) if busy else None
            return {
                "scenario_id": self.scenario.scenario_id,
                "scenarios": self.scenario_choices(),
                "messages": [item.model_dump(mode="json") for item in self.scenario.ui.messages],
                "events": [item.model_dump(mode="json") for item in self.scenario.ui.events],
                "visualizations": [
                    self.scenario.ui.visualizations[key].model_dump(mode="json")
                    for key in VISUALIZATION_ORDER
                    if key in self.scenario.ui.visualizations
                ],
                "active_visualization": self.scenario.ui.active_visualization,
                "busy": busy,
                "cancellable": self.terminal._active_job(self.scenario) is not None,
                # A reconnect can miss server-sent events that were emitted
                # before the browser subscribed.  Keep the current live stage
                # in the state response so the UI can rebuild its panel.
                "live_event": live_event.model_dump(mode="json") if live_event else None,
            }

    def scenario_choices(self) -> list[dict[str, str]]:
        """Return the saved scenarios in menu order without exposing their files."""

        choices: list[dict[str, str]] = []
        for path in sorted(self.store.directory.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True):
            try:
                saved = self.store.load(path.stem)
            except (OSError, ValueError):
                continue
            location = ", ".join(part for part in (saved.request.city, saved.request.state) if part)
            choices.append({
                "scenario_id": saved.scenario_id,
                "label": f"{location} Vaccination Plan" if location else "New scenario",
                "updated_at": saved.updated_at.isoformat(),
            })
        return choices

    def select_scenario(self, scenario_id: str) -> None:
        if self.turn_lock.locked():
            raise RuntimeError("Vaxim is working on a request")
        with self.state_lock:
            self.terminal.scenario = self.store.load(scenario_id)
            self._write_pointer(scenario_id)
            self._sync_visualizations(publish=False)
        self.broker.notify()

    def create_scenario(self) -> None:
        if self.turn_lock.locked():
            raise RuntimeError("Vaxim is working on a request")
        with self.state_lock:
            self.terminal.scenario = Scenario()
            self._persist()
        self.broker.notify()

    def delete_scenario(self, scenario_id: str) -> None:
        """Remove one saved scenario, always leaving the browser with an active one."""

        if self.turn_lock.locked():
            raise RuntimeError("Vaxim is working on a request")
        path = self.store.directory / f"{scenario_id}.json"
        if path.parent.resolve() != self.store.directory.resolve() or not path.is_file():
            raise FileNotFoundError(scenario_id)
        with self.state_lock:
            was_active = scenario_id == self.scenario.scenario_id
            path.unlink()
            if was_active:
                remaining = sorted(self.store.directory.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
                self.terminal.scenario = self.store.load(remaining[0].stem) if remaining else Scenario()
                self._persist()
            self._sync_visualizations(publish=False)
        self.broker.notify()

    def events_after(self, event_id: int, timeout: float = 15.0) -> list[UIEvent]:
        with self.state_lock:
            found = [event for event in self.scenario.ui.events if event.id > event_id]
        if found:
            return found
        self.broker.wait(timeout)
        with self.state_lock:
            return [event for event in self.scenario.ui.events if event.id > event_id]

    def start_turn(self, message: str) -> bool:
        message = message.strip()
        if not message or not self.turn_lock.acquire(blocking=False):
            return False
        turn_id = uuid4().hex
        self.active_turn_id = turn_id
        self.active_processes = []
        self._last_progress = None
        with self.state_lock:
            self.scenario.ui.messages.append(UIMessage(role="user", text=message, turn_id=turn_id))
            self._persist()
        self.broker.notify()
        asyncio.create_task(self._run_turn(message, turn_id))
        return True

    async def _run_turn(self, message: str, turn_id: str) -> None:
        started = time.perf_counter()
        original_scenario = self.scenario
        original_scenario_id = original_scenario.scenario_id
        original_next_event_id = original_scenario.ui.next_event_id
        final_response: str | None = None
        try:
            response = await asyncio.to_thread(self.terminal.execute, message)
            if self.scenario.scenario_id != original_scenario_id:
                with self.state_lock:
                    original_scenario.ui.messages = [
                        item for item in original_scenario.ui.messages if item.turn_id != turn_id
                    ]
                    self.store.save(original_scenario)
                    self.scenario.ui.next_event_id = max(
                        self.scenario.ui.next_event_id,
                        original_next_event_id,
                    )
                    if not any(item.turn_id == turn_id for item in self.scenario.ui.messages):
                        self.scenario.ui.messages.append(UIMessage(role="user", text=message, turn_id=turn_id))
                    self._write_pointer(self.scenario.scenario_id)
                    self._sync_visualizations(publish=False)
                    self._persist()
            active = self.terminal._active_job(self.scenario)
            if active is not None:
                self._publish("job", label=f"Starting {JOB_LABELS.get(active.kind, 'Vaxim task')}")
                while active.status in {"queued", "running"}:
                    await asyncio.sleep(0.25)
                self._sync_visualizations(publish=True)
                if active.status == "succeeded":
                    if self._route_then_uptake_requested(message, active.kind):
                        self._publish("status", label="Route plan complete; starting uptake and animation for the selected candidate")
                        response = await asyncio.to_thread(
                            self.terminal.execute,
                            "Simulate uptake for the selected candidate.",
                        )
                        uptake_job = self.terminal._active_job(self.scenario)
                        if uptake_job is not None:
                            self._publish("job", label=f"Starting {JOB_LABELS.get(uptake_job.kind, 'Vaxim task')}")
                            while uptake_job.status in {"queued", "running"}:
                                await asyncio.sleep(0.25)
                            self._sync_visualizations(publish=True)
                            if uptake_job.status == "succeeded":
                                response = self.terminal._abm_site_answer(message, self.scenario) or await asyncio.to_thread(
                                    self.terminal._job_completion, uptake_job,
                                )
                            elif uptake_job.status == "cancelled":
                                response = f"I stopped {JOB_LABELS.get(uptake_job.kind, 'that task').lower()}."
                            else:
                                self._publish("fallback", text="The uptake stage stopped before it could finish")
                                response = self._job_failure_response(uptake_job.kind, uptake_job.error)
                    else:
                        response = await asyncio.to_thread(self.terminal._job_completion, active)
                elif active.status == "cancelled":
                    response = f"I stopped {JOB_LABELS.get(active.kind, 'that task').lower()}."
                else:
                    self._publish("fallback", text="The task stopped before it could finish")
                    response = self._job_failure_response(active.kind, active.error)
            self._sync_visualizations(publish=True)
            response = self._browser_response(message, response)
            final_response = response or "I’m ready for your next request."
            self._finish_response(final_response, turn_id, time.perf_counter() - started)
        except Exception:
            self._publish("fallback", text="Vaxim could not complete this request")
            final_response = "I couldn't complete that request. Please check the local configuration and try again."
            self._finish_response(
                final_response,
                turn_id,
                time.perf_counter() - started,
            )
        finally:
            self.turn_lock.release()
            if final_response is not None:
                self._publish("response", text=final_response)
            self.active_turn_id = None
            self.broker.notify()

    def _browser_response(self, request: str, response: str) -> str:
        """Keep explicit terminal commands useful without exposing raw metadata."""

        command = request.strip().partition(" ")[0].casefold()
        if command == "/new":
            return "Started a new Vaxim scenario. What would you like to plan?"
        if command == "/resume":
            return "Resumed the saved Vaxim scenario."
        if command == "/status":
            selected = self.scenario.selected_candidate_id
            return (
                f"Your scenario is ready. The selected candidate is **{selected}**."
                if selected else
                "Your scenario is ready. No candidate has been selected yet."
            )
        if command == "/artifacts":
            return (
                "Your generated outputs are available from the visualization rail."
                if self.scenario.artifacts else
                "No generated outputs are available yet."
            )
        if command in {"/jobs", "/job"}:
            jobs = list(self.scenario.jobs.values())
            if not jobs:
                return "There is no task history for this scenario yet."
            latest = jobs[-1]
            label = JOB_LABELS.get(latest.kind, "Vaxim task")
            status = {
                "queued": "waiting to start",
                "running": "in progress",
                "succeeded": "complete",
                "failed": "stopped before completion",
                "interrupted": "interrupted",
                "cancelled": "cancelled",
            }[latest.status]
            return f"The latest task, **{label}**, is {status}."
        return response

    @staticmethod
    def _job_failure_response(kind: str, error: str | None) -> str:
        """Return an actionable browser-safe explanation for a failed job."""

        label = JOB_LABELS.get(kind, "that task").lower()
        detail = error or "The job stopped without recording a cause."
        if "Application Control policy has blocked this file" in detail:
            return (
                f"{label.capitalize()} was blocked by Windows Application Control: "
                "it prevented PyArrow, required by Overture Maps, from loading. "
                "Vaxim will use its OSM housing fallback when that service is available; "
                "otherwise ask IT to allow PyArrow's dataset extension and retry."
            )
        return f"I couldn't complete {label}: {detail}."

    def _finish_response(self, response: str, turn_id: str, elapsed: float) -> None:
        with self.state_lock:
            message = UIMessage(
                role="assistant",
                text=response,
                turn_id=turn_id,
                elapsed_seconds=elapsed,
                processes=list(self.active_processes),
            )
            self.scenario.ui.messages.append(message)
            self._persist()

    def cancel_active(self) -> bool:
        active = self.terminal._active_job(self.scenario)
        if active is None:
            return False
        self.terminal.jobs.cancel(self.scenario, active.id)
        self._persist()
        return True

    def _slot(self, key: str, path: str | Path, artifact_id: str, *, mode: str | None = None, publish: bool) -> None:
        resolved = Path(path).resolve()
        if not resolved.is_file():
            return
        current = self.scenario.ui.visualizations.get(key)
        if current and current.path == str(resolved):
            return
        self.scenario.ui.visualizations[key] = UIVisualization(
            key=key,
            label=VISUALIZATION_LABELS[key],
            path=str(resolved),
            artifact_id=artifact_id,
            mode=mode,
        )
        self.scenario.ui.active_visualization = key
        if publish:
            self._publish("visualization", label=f"{VISUALIZATION_LABELS[key]} ready", visualization=key)

    def _sync_visualizations(self, *, publish: bool) -> None:
        with self.state_lock:
            for artifact in self.scenario.artifacts.values():
                if artifact.kind == "synthetic_population" and artifact.paths.get("map"):
                    self._slot("population", artifact.paths["map"], artifact.id, publish=publish)
                elif artifact.kind == "candidate_map" and artifact.paths.get("html"):
                    self._slot("candidates", artifact.paths["html"], artifact.id, publish=publish)
                elif artifact.kind == "route_plan" and artifact.paths.get("map"):
                    self._slot("routes", artifact.paths["map"], artifact.id, mode="map", publish=publish)
                    self._slot("animation", artifact.paths["map"], artifact.id, mode="animation", publish=publish)
                elif artifact.kind == "uptake_simulation":
                    uptake = artifact.paths.get("map") or artifact.paths.get("uptake_map")
                    if uptake:
                        self._slot("uptake", uptake, artifact.id, publish=publish)
                    animation = artifact.paths.get("mobility_map") or artifact.paths.get("animation")
                    if animation and Path(animation).name == "integrated_animation.html":
                        self._slot("abm", animation, artifact.id, publish=publish)
            self._persist()

    def visualization_target(self, key: str, relative_path: str) -> Path:
        with self.state_lock:
            visualization = self.scenario.ui.visualizations.get(key)
        if visualization is None:
            raise FileNotFoundError(key)
        root = Path(visualization.path).resolve().parent
        target = (root / relative_path).resolve()
        try:
            target.relative_to(root)
        except ValueError as exc:
            raise PermissionError(relative_path) from exc
        if not target.is_file():
            raise FileNotFoundError(relative_path)
        return target


def create_app(
    scenarios_dir: str | Path = ".vaxim/scenarios",
    *,
    use_llm: bool = True,
    controller: UIController | None = None,
) -> FastAPI:
    controller = controller or UIController(scenarios_dir, use_llm=use_llm)
    app = FastAPI(title="Vaxim", docs_url=None, redoc_url=None)
    app.state.controller = controller

    @app.get("/", response_class=HTMLResponse)
    def index():
        return FileResponse(UI_ROOT / "index.html")

    @app.get("/assets/{asset_name}")
    def asset(asset_name: str):
        path = (
            PROJECT_ROOT / asset_name
            if asset_name in {"vaxim_logo.png", "favicon.png", "mini_logo.png"}
            else UI_ROOT / asset_name
        )
        if not path.is_file() or path.parent not in {UI_ROOT, PROJECT_ROOT}:
            raise HTTPException(404)
        return FileResponse(path)

    @app.get("/api/state")
    def state():
        return controller.state_payload()

    @app.post("/api/messages", status_code=202)
    async def messages(request: MessageRequest):
        if not controller.start_turn(request.message):
            raise HTTPException(409, "Vaxim is already working on a request")
        return {"accepted": True}

    @app.post("/api/cancel")
    def cancel():
        if not controller.cancel_active():
            raise HTTPException(409, "No active job")
        return {"cancelled": True}

    @app.post("/api/scenarios", status_code=201)
    def new_scenario():
        try:
            controller.create_scenario()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        return controller.state_payload()

    @app.post("/api/scenarios/select")
    def select_scenario(request: ScenarioSelectionRequest):
        try:
            controller.select_scenario(request.scenario_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        except (FileNotFoundError, ValueError):
            raise HTTPException(404, "Saved scenario not found") from None
        return controller.state_payload()

    @app.post("/api/scenarios/delete")
    def delete_scenario(request: ScenarioSelectionRequest):
        try:
            controller.delete_scenario(request.scenario_id)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from None
        except FileNotFoundError:
            raise HTTPException(404, "Saved scenario not found") from None
        return controller.state_payload()

    @app.get("/api/events")
    async def events(after: int = Query(default=0, ge=0)):
        async def stream() -> Iterator[str]:
            cursor = after
            while True:
                batch = await asyncio.to_thread(controller.events_after, cursor, 15.0)
                if not batch:
                    yield ": keep-alive\n\n"
                    continue
                for event in batch:
                    cursor = max(cursor, event.id)
                    yield f"id: {event.id}\ndata: {event.model_dump_json()}\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.get("/visualizations/{key}/{relative_path:path}")
    def visualization(key: str, relative_path: str):
        try:
            target = controller.visualization_target(key, relative_path)
        except PermissionError:
            raise HTTPException(403) from None
        except FileNotFoundError:
            raise HTTPException(404) from None
        media_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        # Generated maps can share a filename across scenarios.  The browser
        # receives a scenario/artifact-specific iframe URL, and this header
        # prevents a stale generated document being reused on a county switch.
        return FileResponse(target, media_type=media_type, headers={"Cache-Control": "no-store"})

    return app


def main() -> None:
    import uvicorn

    host, port = "127.0.0.1", 8765
    threading.Timer(0.8, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
