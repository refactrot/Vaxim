"""Structured intake and dispatch contracts."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field, PrivateAttr

class SpecialistTask(BaseModel):
    """One schema-constrained, user-authored delegation from the master."""

    specialist: Literal["research", "data", "optimize", "route", "abm", "results"]
    intent: str = ""
    actions: list[str] = Field(default_factory=list)

class DispatchDecision(BaseModel):
    """Compatibility view of a schema-constrained specialist decision."""

    agents: list[str] = Field(default_factory=list)
    tasks: list[SpecialistTask] = Field(default_factory=list)

class IntakeFacts(BaseModel):
    """Only user-stated context extracted from a first terminal message."""

    city: str | None = None
    state: str | None = None
    outbreak: str | None = None

class TurnIntent(IntakeFacts):
    """Strict, user-authored operational intent for one conversational turn."""

    routing_requested: bool = False
    route_candidate_id: str | None = None
    route_van_count: int | None = Field(default=None, ge=1, le=99)
    agents: list[str] = Field(default_factory=list)
    tasks: list[SpecialistTask] = Field(default_factory=list)
    _model_parsed: bool = PrivateAttr(default=False)

    @property
    def model_parsed(self) -> bool:
        return self._model_parsed
