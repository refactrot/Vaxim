"""Durable, user-controlled state for the master-agent terminal.

The terminal stores only compact metadata in its scenario JSON.  Large spatial
and agent-level outputs remain files, referenced by :class:`Artifact` records.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from .models import DeploymentRequest


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Artifact(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    kind: str
    producer: str
    paths: dict[str, str] = Field(default_factory=dict)
    summary: dict[str, Any] = Field(default_factory=dict)
    input_artifact_ids: list[str] = Field(default_factory=list)
    provenance: list[dict[str, str]] = Field(default_factory=list)
    seed: int | None = None
    created_at: datetime = Field(default_factory=_now)


class PlacementCandidate(BaseModel):
    """One selectable result from an optimizer frontier; never a recommendation."""

    id: str
    source: Literal["routine", "triangle", "split_fleet", "manual"]
    title: str
    site_ids: list[str] = Field(default_factory=list)
    metrics: dict[str, float | int | str] = Field(default_factory=dict)
    artifact_id: str | None = None
    demand_artifact_id: str | None = None
    map_artifact_id: str | None = None


class RouteArtifact(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    candidate_id: str
    artifact_id: str
    feasibility: Literal["feasible", "partial", "blocked"]


class BehaviorModelArtifact(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    artifact_id: str
    population_artifact_id: str | None = None
    calibration_label: str = "synthetic behavioral scenario"


class SimulationArtifact(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    artifact_id: str
    candidate_id: str
    behavior_model_id: str
    caveat: str = "Synthetic behavioral scenario; not an observed behavioral forecast."


class UIMessage(BaseModel):
    """One durable message rendered by the local browser interface."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    role: Literal["user", "assistant"]
    text: str
    turn_id: str
    elapsed_seconds: float | None = None
    processes: list[str] = Field(default_factory=list)
    progress_checks: list[str] = Field(default_factory=list)
    presentation: Literal["response", "progress"] = "response"
    created_at: datetime = Field(default_factory=_now)


class UIEvent(BaseModel):
    """A concise, presentation-safe event for a single browser turn."""

    id: int
    turn_id: str
    kind: Literal["status", "job", "progress", "fallback", "response", "chat", "visualization"]
    label: str = ""
    text: str = ""
    percent: int | None = Field(default=None, ge=0, le=100)
    visualization: str | None = None
    created_at: datetime = Field(default_factory=_now)


class UIVisualization(BaseModel):
    """One visualization slot backed by a registered artifact path."""

    key: Literal["population", "candidates", "routes", "animation", "uptake", "abm", "comparison"]
    label: str
    path: str
    artifact_id: str
    mode: Literal["map", "animation"] | None = None
    created_at: datetime = Field(default_factory=_now)


class UIPresentationState(BaseModel):
    """Browser-only state kept alongside the durable workflow scenario."""

    messages: list[UIMessage] = Field(default_factory=list)
    events: list[UIEvent] = Field(default_factory=list)
    visualizations: dict[str, UIVisualization] = Field(default_factory=dict)
    active_visualization: str | None = None
    next_event_id: int = 1


JobStatus = Literal["queued", "running", "succeeded", "failed", "interrupted", "cancelled"]


class JobRecord(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    kind: str
    status: JobStatus = "queued"
    requested_by: str = "user"
    message: str = ""
    artifact_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    def set_status(self, status: JobStatus, *, message: str = "", error: str | None = None) -> None:
        self.status, self.message, self.error, self.updated_at = status, message, error, _now()


class AutonomousStep(BaseModel):
    """One bounded specialist action and its evidence-based progress check."""

    specialist: str
    intent: str = ""
    actions: list[str] = Field(default_factory=list)
    route_candidate_id: str | None = None
    route_van_count: int | None = Field(default=None, ge=1, le=99)
    status: Literal["queued", "running", "succeeded", "blocked", "corrupt", "deferred"] = "queued"
    summary: str = ""
    check: str = ""
    job_ids: list[str] = Field(default_factory=list)
    artifact_ids: list[str] = Field(default_factory=list)
    retry_count: int = 0


class AutonomousRun(BaseModel):
    """Durable, per-prompt supervisor state; never an unrestricted agent trace."""

    id: str = Field(default_factory=lambda: uuid4().hex)
    prompt: str
    max_cycles: int = 5
    cycles_used: int = 0
    status: Literal["running", "complete", "blocked", "deferred", "failed"] = "running"
    plan_summary: str = ""
    steps: list[AutonomousStep] = Field(default_factory=list)
    terminal_reason: str = ""
    next_step: str | None = None
    final_summary: str | None = None
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    def touch(self) -> None:
        self.updated_at = _now()


class Scenario(BaseModel):
    """A shared artifact graph owned by a user, not by any specialist agent."""

    scenario_id: str = Field(default_factory=lambda: uuid4().hex)
    request: DeploymentRequest = Field(default_factory=DeploymentRequest)
    artifacts: dict[str, Artifact] = Field(default_factory=dict)
    candidates: dict[str, PlacementCandidate] = Field(default_factory=dict)
    selected_candidate_id: str | None = None
    routes: dict[str, RouteArtifact] = Field(default_factory=dict)
    behavior_models: dict[str, BehaviorModelArtifact] = Field(default_factory=dict)
    simulations: dict[str, SimulationArtifact] = Field(default_factory=dict)
    jobs: dict[str, JobRecord] = Field(default_factory=dict)
    autonomous_runs: dict[str, AutonomousRun] = Field(default_factory=dict)
    history: list[dict[str, str]] = Field(default_factory=list)
    ui: UIPresentationState = Field(default_factory=UIPresentationState)
    updated_at: datetime = Field(default_factory=_now)

    def touch(self) -> None:
        self.updated_at = _now()

    def update_request(self, **updates: Any) -> set[str]:
        """Apply stated request facts and invalidate only affected descendants.

        Scenario JSON is the workflow checkpoint, so invalidation belongs here
        rather than in prompts or terminal branches.  Geography changes make
        every spatial artifact stale.  Disease changes retain expensive,
        geography-only population/mobility artifacts but invalidate validation
        and all vaccination-plan descendants.
        """

        payload = self.request.model_dump()
        changed = {key for key, value in updates.items() if value is not None and payload.get(key) != value}
        if not changed:
            return set()
        payload.update({key: value for key, value in updates.items() if value is not None})
        self.request = self.request.model_validate(payload)

        location_changed = bool(changed & {"city", "state", "geography_scope"})
        if changed & {"city", "state"} and "geography_scope" not in updates:
            self.request.geography_scope = None
        disease_changed = "outbreak" in changed
        planning_changed = bool(changed & {
            "mobile_units", "minimum_mobile_units", "site_flexibility", "planning_emphasis",
            "coverage_target", "equity_weight", "resource_budget", "optimizer_data_path",
            "depot_ids", "required_stop_ids", "optional_stop_ids",
        })
        if location_changed:
            self.artifacts.clear()
            self.candidates.clear()
            self.selected_candidate_id = None
            self.routes.clear()
            self.behavior_models.clear()
            self.simulations.clear()
        elif disease_changed:
            retained = {
                key: artifact for key, artifact in self.artifacts.items()
                if artifact.kind in {"synthetic_population", "weekly_mobility"}
            }
            self.artifacts = retained
            self.candidates.clear()
            self.selected_candidate_id = None
            self.routes.clear()
            self.behavior_models.clear()
            self.simulations.clear()
        elif planning_changed:
            stale = {
                key for key, artifact in self.artifacts.items()
                if artifact.kind in {"frontier_csv", "candidate_map", "site_demand", "route_plan", "abm_uptake_request", "uptake_simulation", "infection_comparison"}
            }
            self.artifacts = {key: artifact for key, artifact in self.artifacts.items() if key not in stale}
            self.candidates.clear()
            self.selected_candidate_id = None
            self.routes.clear()
            self.simulations.clear()
        elif changed & {"planning_horizon_days", "campaign_start_date"}:
            self.artifacts = {key: artifact for key, artifact in self.artifacts.items()
                              if artifact.kind not in {"route_plan", "abm_uptake_request", "uptake_simulation", "infection_comparison"}}
            self.routes.clear()
            self.simulations.clear()
        # A removed spatial artifact must disappear from the browser too,
        # including during a city/county clarification with no replacement yet.
        self.ui.visualizations = {key: view for key, view in self.ui.visualizations.items()
                                  if view.artifact_id in self.artifacts}
        if self.ui.active_visualization not in self.ui.visualizations:
            self.ui.active_visualization = next(iter(self.ui.visualizations), None)
        self.touch()
        return changed

    def add_artifact(self, artifact: Artifact) -> Artifact:
        self.artifacts[artifact.id] = artifact
        self.touch()
        return artifact

    def add_candidate(self, candidate: PlacementCandidate) -> PlacementCandidate:
        if candidate.id in self.candidates:
            raise ValueError(f"Candidate {candidate.id!r} already exists in this scenario")
        self.candidates[candidate.id] = candidate
        self.touch()
        return candidate

    def select_candidate(self, candidate_id: str) -> PlacementCandidate:
        try:
            candidate = self.candidates[candidate_id]
        except KeyError as exc:
            raise ValueError(f"Unknown candidate {candidate_id!r}; use /show candidates first") from exc
        self.selected_candidate_id = candidate.id
        self.touch()
        return candidate

    def add_job(self, job: JobRecord) -> JobRecord:
        if any(item.status in {"queued", "running"} for item in self.jobs.values()):
            raise ValueError("This scenario already has an active write-producing job; inspect it with /jobs")
        self.jobs[job.id] = job
        self.touch()
        return job

    def append_history(self, role: str, text: str) -> None:
        self.history.append({"role": role, "text": text})
        self.touch()


class ScenarioStore:
    """File-backed scenario persistence, including restart-safe job recovery."""

    def __init__(self, directory: str | Path = ".vaxim/scenarios") -> None:
        self.directory = Path(directory)

    def save(self, scenario: Scenario) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{scenario.scenario_id}.json"
        path.write_text(scenario.model_dump_json(indent=2), encoding="utf-8")
        from .demo_cache import save_artifact_snapshot
        save_artifact_snapshot(scenario, self.directory)
        return path

    def load(self, scenario_id: str) -> Scenario:
        path = self.directory / f"{scenario_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"No saved Vaxim scenario exists for {scenario_id!r}.")
        scenario = Scenario.model_validate_json(path.read_text(encoding="utf-8"))
        changed = False
        for job in scenario.jobs.values():
            if job.status in {"queued", "running"}:
                job.set_status("interrupted", message="Terminal stopped before this job completed; resubmit it explicitly.")
                changed = True
        if changed:
            self.save(scenario)
        return scenario
