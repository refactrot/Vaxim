"""Serializable state for the interactive, tool-calling deployment workflow."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from .models import DeploymentRequest, DeploymentPlan, EpidemiologyBrief, SimulationResult


WorkflowStatus = Literal["running", "waiting_for_user", "complete", "failed"]


class WorkflowRun(BaseModel):
    """A checkpointable conversation and its stage artifacts."""

    run_id: str = Field(default_factory=lambda: uuid4().hex)
    status: WorkflowStatus = "running"
    request: DeploymentRequest = Field(default_factory=DeploymentRequest)
    location_valid: bool | None = None
    vaccine_eligible: bool | None = None
    research: EpidemiologyBrief | None = None
    population_path: str | None = None
    candidates: list[DeploymentPlan] = Field(default_factory=list)
    simulations: list[SimulationResult] = Field(default_factory=list)
    final_report: str | None = None
    pending_question: str | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)
    errors: list[dict[str, str]] = Field(default_factory=list)
    revision_count: int = 0
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def touch(self) -> None:
        self.updated_at = datetime.now(timezone.utc)

    def clear_from(self, stage: Literal["research", "population", "optimizer", "simulator", "report"]) -> None:
        """Discard only artifacts downstream of a user-requested refinement."""
        order = ["research", "population", "optimizer", "simulator", "report"]
        affected = set(order[order.index(stage):])
        if "research" in affected:
            self.research = None
        if "population" in affected:
            self.population_path = None
        if "optimizer" in affected:
            self.candidates = []
        if "simulator" in affected:
            self.simulations = []
        if "report" in affected:
            self.final_report = None
