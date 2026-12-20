"""Structured intake and dispatch contracts."""
from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field, PrivateAttr

class SpecialistTask(BaseModel):
    """One schema-constrained, user-authored delegation from the master."""

    specialist: Literal["validation", "research", "data", "optimize", "route", "abm", "results"]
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

    turn_kind: Literal["auto", "conversation", "work"] = Field(default="auto", description="Always explicitly choose conversation or work. Explanations of what a tool would do, hypothetical budgets and social replies are conversation with no tasks or input updates. Work means requesting execution, requesting actual plan-specific results, or supplying a pending setup choice. auto is legacy compatibility only.")
    plan_requested: bool = False
    plan_summary: str | None = None
    resume_pending: bool = Field(default=False, description="The user authorizes continuing the saved pending work, including a confirmation or a reply supplying requested inputs. Do not resume on a question, hypothetical, refusal or social reply.")
    geography_scope: Literal["city", "county"] | None = Field(default=None, description="Scope actually selected by the user, including an answer to the pending city/county question. Resolve references using saved geography. Do not infer a selection from a question, hypothetical or unresolved answer.")
    planning_horizon_days: int | None = Field(default=None, ge=1, le=365, description="Only a campaign duration actually supplied or changed by the user, never a guessed default.")
    minimum_mobile_units: int | None = Field(default=None, ge=1, le=99, description="Lower bound of the requested number of candidate mobile clinic LOCATIONS/SITES to compare. A range of one to six locations means 1, even if no vans are mentioned.")
    mobile_units: int | None = Field(default=None, ge=1, le=99, description="Upper bound or exact count of candidate mobile clinic LOCATIONS/SITES to compare. One to six locations means 6. This placement count is separate from route_van_count.")
    site_flexibility: Literal["all_eligible", "fixed_default_depots"] | None = None
    planning_emphasis: Literal["coverage", "mua", "resources"] | None = None
    routing_requested: bool = Field(default=False, description="The user asks to execute routing now, including polite requests, corrections or confirmation of pending routing. This is authorization to route, not merely a mention of routes.")
    route_candidate_id: str | None = Field(default=None, description="Candidate explicitly chosen by the user for selection/routing, normalized to its available ID. Resolve references from saved context; never turn a recommendation or comparison into a selection.")
    route_van_count: int | None = Field(default=None, ge=1, le=99)
    agents: list[str] = Field(default_factory=list)
    tasks: list[SpecialistTask] = Field(default_factory=list)
    _model_parsed: bool = PrivateAttr(default=False)
    _provider_failed: bool = PrivateAttr(default=False)

    @property
    def model_parsed(self) -> bool:
        return self._model_parsed


class ClarificationTurnIntent(TurnIntent):
    """Require an explicit model decision while validation awaits clarification."""

    turn_kind: Literal["conversation", "work"]
    resume_pending: bool
    geography_scope: Literal["city", "county"] | None = Field(
        description="Required decision: the user's selected geographic scope, or null when this message does not resolve scope. Interpret the reply in the context of the pending question."
    )


class RoutingInputs(BaseModel):
    """Require an explicit semantic decision for omitted routing arguments."""

    route_candidate_id: str | None = Field(
        description="The candidate actually selected by the user, resolved against the supplied candidate IDs and conversation. Ordinals and written numbers identify candidates too. Null only when no user choice or saved selection resolves it. Never choose a candidate yourself."
    )
    route_van_count: int | None = Field(
        ge=1, le=99,
        description="Actual number of routing vans stated by the user, including written numbers or a saved routing budget confirmed in this turn. Separate from the number of placement sites. Null when unknown."
    )
