"""Shared scenario-backed runtime and guarded specialist tool registry.

The master and every specialist share one :class:`AgentContext`.  Specialists
can only invoke tools from their own catalog; every write is checked again here
for explicit authorization and prerequisites before it reaches
``MasterOperations``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from .candidates import candidate_table, import_frontier_csv
from .demo_cache import enabled as demo_cache_enabled, reuse_population, reuse_local_population, reuse_route, reuse_triangle, reuse_simulation
from .jobs import ManagedJobRunner
from .operations import (
    MasterOperations,
    MobilityRequest,
    PopulationRequest,
    RouteRequest,
    TriangleRequest,
    UptakeRequest,
)
from .scenario import Artifact, JobRecord, Scenario, ScenarioStore
from .validation import VaccineEligibilityChecker


SpecialistName = Literal[
    "intake_validation", "research", "data", "optimization", "routing", "abm", "results_context"
]
ActionName = Literal[
    "validate", "research", "prepare_population", "prepare_mobility", "optimize", "import_frontier",
    "select_candidate", "route", "train_behavior", "link_abm", "simulate_uptake", "compare_infection", "inspect", "cancel",
]


class SpecialistResult(BaseModel):
    """Typed, user-safe output returned by every specialist."""

    summary: str
    artifact_ids: list[str] = Field(default_factory=list)
    job_ids: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    requested_follow_up: str | None = None
    provenance: list[dict[str, str]] = Field(default_factory=list)
    next_state: dict[str, Any] = Field(default_factory=dict)


class ToolFailure(BaseModel):
    code: str
    message: str
    diagnostic: str | None = None
    retryable: bool = False


class SpecialistToolError(RuntimeError):
    """Structured error with a safe public message and retained diagnostics."""

    def __init__(self, failure: ToolFailure) -> None:
        super().__init__(failure.message)
        self.failure = failure


@dataclass(slots=True)
class AgentContext:
    scenario: Scenario
    store: ScenarioStore
    operations: MasterOperations
    jobs: ManagedJobRunner
    user_message: str
    llm: object | None = None
    registry: Any | None = None
    turn_intent: Any | None = None
    authorizations: set[str] = field(default_factory=set)
    status_callback: Callable[[str], None] | None = None
    event_callback: Callable[[str, dict[str, Any]], None] | None = None
    behavior_model_resolver: Callable[[Scenario], Path | None] | None = None

    @property
    def active_job(self) -> JobRecord | None:
        return next((job for job in self.scenario.jobs.values() if job.status in {"queued", "running"}), None)

    def status(self, text: str) -> None:
        if self.status_callback is not None:
            self.status_callback(text)

    def event(self, name: str, **payload: Any) -> None:
        if self.event_callback is not None:
            self.event_callback(name, payload)


class ScenarioToolRegistry:
    """Permission-scoped gateway to all scenario inspection and mutation."""

    CATALOGS: dict[str, frozenset[str]] = {
        "intake_validation": frozenset({"validate"}),
        "research": frozenset({"research"}),
        "data": frozenset({"prepare_population", "prepare_mobility"}),
        "optimization": frozenset({"optimize", "import_frontier"}),
        "routing": frozenset({"select_candidate", "route"}),
        "abm": frozenset({"train_behavior", "link_abm", "simulate_uptake", "compare_infection"}),
        "results_context": frozenset({"inspect", "select_candidate", "cancel"}),
    }

    def __init__(self, checker: VaccineEligibilityChecker | None = None, researcher: Callable | None = None) -> None:
        self.checker = checker or VaccineEligibilityChecker()
        self.researcher = researcher

    def _guard(self, specialist: str, tool: str, context: AgentContext, *, write: bool = False) -> None:
        if tool not in self.CATALOGS.get(specialist, frozenset()):
            raise SpecialistToolError(ToolFailure(
                code="tool_not_permitted",
                message=f"The {specialist} specialist is not permitted to use {tool}.",
                diagnostic=f"catalog={sorted(self.CATALOGS.get(specialist, frozenset()))}",
            ))
        if write and tool not in context.authorizations:
            raise SpecialistToolError(ToolFailure(
                code="authorization_required",
                message="That work was not started because this turn did not explicitly authorize it.",
                diagnostic=f"tool={tool}; authorizations={sorted(context.authorizations)}",
            ))
        if write and tool != "cancel" and context.active_job is not None:
            active = context.active_job
            raise SpecialistToolError(ToolFailure(
                code="active_job_conflict",
                message=f"Another managed job is already {active.status}: {active.kind} ({active.id}).",
                diagnostic=active.model_dump_json(),
                retryable=True,
            ))

    @staticmethod
    def _validated_artifact(scenario: Scenario) -> Artifact | None:
        city, state = scenario.request.city, scenario.request.state
        target = f"{city}, {state}"
        return next((
            artifact for artifact in reversed(list(scenario.artifacts.values()))
            if artifact.kind == "study_validation"
            and artifact.summary.get("location", {}).get("name") == target
            and (artifact.summary.get("disease", {}).get("disease") or "") == (scenario.request.outbreak or "").casefold()
        ), None)

    def validate(self, context: AgentContext, *, vaccine_required: bool = True) -> SpecialistResult:
        self._guard("intake_validation", "validate", context)
        scenario = context.scenario
        city, state, disease = scenario.request.city, scenario.request.state, scenario.request.outbreak
        if not city or not state:
            return SpecialistResult(
                summary="Study validation is waiting for a county/city and two-letter state code.",
                blockers=["A valid U.S. study location is required before dependent work can start."],
                requested_follow_up="Which U.S. county or city and state should I use?",
            )
        existing = self._validated_artifact(scenario)
        if existing is not None:
            valid = existing.summary.get("location", {}).get("valid") is True
            has_vaccine = existing.summary.get("disease", {}).get("has_vaccine", True)
            if valid and (not vaccine_required or has_vaccine):
                return SpecialistResult(summary="Reused the saved study validation.", artifact_ids=[existing.id])

        location_valid = self.checker.validate_location(city, state)
        fact = self.checker.vaccine_fact(disease) if disease else None
        summary = {
            "location": {"name": f"{city}, {state}", "valid": location_valid, "source": "OpenStreetMap Nominatim"},
            "disease": fact or {"disease": (disease or "").casefold(), "recognized": False},
        }
        provenance = [{"location_source": "https://nominatim.openstreetmap.org/"}]
        if fact and fact.get("source"):
            provenance.append({"disease_source": str(fact["source"])})
        artifact = scenario.add_artifact(Artifact(
            kind="study_validation", producer="IntakeValidationAgent", summary=summary, provenance=provenance,
        ))
        context.store.save(scenario)
        if not location_valid:
            return SpecialistResult(
                summary=f"I could not validate {city}, {state} as a U.S. county/city.", artifact_ids=[artifact.id],
                blockers=["Dependent research, data, optimization, routing, and ABM work is stopped."],
                requested_follow_up="Can you confirm the U.S. county or city and its two-letter state code?", provenance=provenance,
            )
        if disease and fact is None and vaccine_required:
            return SpecialistResult(
                summary=f"I could not verify {disease!r} in Vaxim's infectious-disease vaccine registry.",
                artifact_ids=[artifact.id], blockers=["No vaccination work can start until the disease is validated."],
                requested_follow_up="Which disease should I use?", provenance=provenance,
            )
        if fact is not None and not fact["has_vaccine"] and vaccine_required:
            return SpecialistResult(
                summary=f"{city}, {state} is valid and {fact['disease'].upper()} is infectious, but no preventive vaccine is currently available.",
                artifact_ids=[artifact.id], blockers=["Vaxim cannot create a vaccination deployment plan for this disease."],
                provenance=provenance,
            )
        detail = f"; {fact['disease']} is infectious and has a preventive vaccine" if fact and fact["has_vaccine"] else ""
        return SpecialistResult(summary=f"Validated {city}, {state}{detail}.", artifact_ids=[artifact.id], provenance=provenance)

    def require_valid_study(self, context: AgentContext, *, vaccine_required: bool = True) -> Artifact:
        artifact = self._validated_artifact(context.scenario)
        if artifact is None:
            raise SpecialistToolError(ToolFailure(code="validation_required", message="Validate the study location first."))
        if artifact.summary.get("location", {}).get("valid") is not True:
            raise SpecialistToolError(ToolFailure(code="invalid_location", message="The study location did not pass validation."))
        disease = artifact.summary.get("disease", {})
        if vaccine_required and context.scenario.request.outbreak and disease.get("has_vaccine") is not True:
            raise SpecialistToolError(ToolFailure(code="ineligible_vaccine", message="The current disease is not eligible for vaccination planning."))
        return artifact

    def research(self, context: AgentContext) -> SpecialistResult:
        self._guard("research", "research", context, write=True)
        self.require_valid_study(context)
        scenario = context.scenario
        if not scenario.request.outbreak:
            raise SpecialistToolError(ToolFailure(code="missing_outbreak", message="Research requires a stated outbreak or disease."))
        researcher = self.researcher
        if researcher is None:
            from .research import GeminiGroundedResearcher
            researcher = GeminiGroundedResearcher()
        try:
            brief = researcher(scenario.request)
        except Exception as exc:
            raise SpecialistToolError(ToolFailure(
                "research_failed", "Cited outbreak research could not be completed.",
                diagnostic=f"{type(exc).__name__}: {exc}", retryable=True,
            )) from exc
        sources = list(getattr(brief, "sources", []) or [])
        if not sources:
            raise SpecialistToolError(ToolFailure(code="uncited_research", message="Research was rejected because it contained no verifiable citations."))
        provenance = [{"title": source.title, "url": source.url} for source in sources]
        artifact = scenario.add_artifact(Artifact(
            kind="epidemiology_research", producer="ResearchAgent", summary=brief.model_dump(mode="json"), provenance=provenance,
        ))
        context.store.save(scenario)
        return SpecialistResult(
            summary=f"Completed cited outbreak research using {len(sources)} verifiable sources.",
            artifact_ids=[artifact.id], provenance=provenance,
        )

    def prepare_population(self, context: AgentContext, request: PopulationRequest | None = None) -> SpecialistResult:
        self._guard("data", "prepare_population", context, write=True)
        self.require_valid_study(context, vaccine_required=False)
        scenario = context.scenario
        cache_matches_request = request is None or (
            request.population_size is None
            and (not request.city or request.city.casefold() == (scenario.request.city or "").casefold())
            and (not request.state or request.state.casefold() == (scenario.request.state or "").casefold())
        )
        if cache_matches_request and demo_cache_enabled():
            cached = reuse_population(scenario, context.store) or reuse_local_population(scenario, request.data_dir if request else "data")
            if cached is not None:
                context.store.save(scenario)
                source = "the current scenario" if cached.producer != "DemoCache" else "a saved scenario"
                return SpecialistResult(
                    summary=f"Reused the synthetic population from {source} and rendered the map from cached point data; no population job was run.",
                    artifact_ids=[cached.id], next_state={"demo_cache": True, "source": source},
                )
        if request is None:
            job = context.operations.queue_data_preparation(
                scenario, county=scenario.request.city or "", state=scenario.request.state or "",
            )
        elif request.population_size is None:
            job = context.operations.queue_data_preparation(
                scenario, county=request.city or scenario.request.city or "",
                state=request.state or scenario.request.state or "", data_dir=request.data_dir,
            )
        else:
            job = context.operations.queue_population(scenario, request)
        context.store.save(scenario)
        job_ids = [job.id] if hasattr(job, "id") else []
        return SpecialistResult(
            summary=f"Queued synthetic-population preparation for {scenario.request.city}, {scenario.request.state}.",
            job_ids=job_ids, next_state={"job_status": getattr(job, "status", "queued")},
        )

    def prepare_mobility(self, context: AgentContext, request: MobilityRequest) -> SpecialistResult:
        self._guard("data", "prepare_mobility", context, write=True)
        self.require_valid_study(context, vaccine_required=False)
        if not Path(request.population_csv).is_file():
            raise SpecialistToolError(ToolFailure(code="missing_population", message="Weekly mobility requires a prepared population CSV."))
        job = context.operations.queue_mobility(context.scenario, request)
        context.store.save(context.scenario)
        return SpecialistResult(summary="Queued weekly mobility preparation.", job_ids=[job.id] if hasattr(job, "id") else [], next_state={"job_status": getattr(job, "status", "queued")})

    def optimize(self, context: AgentContext, request: TriangleRequest) -> SpecialistResult:
        self._guard("optimization", "optimize", context, write=True)
        self.require_valid_study(context)
        if not Path(request.population_csv).is_file():
            raise SpecialistToolError(ToolFailure(code="missing_population", message="Optimization requires a prepared population artifact."))
        if demo_cache_enabled():
            cached = reuse_triangle(context.scenario, context.store, request)
            if cached is not None:
                context.store.save(context.scenario)
                return SpecialistResult(
                    summary=f"Reused {len(cached)} saved plan-triangle profiles for this live demonstration; no optimizer job was run.",
                    artifact_ids=sorted({candidate.artifact_id for candidate in cached if candidate.artifact_id}),
                    next_state={"demo_cache": True, "candidate_ids": [candidate.id for candidate in cached]},
                )
        mobility = next((artifact for artifact in reversed(list(context.scenario.artifacts.values()))
                         if artifact.kind == "weekly_mobility" and artifact.paths.get("legs") and artifact.paths.get("poi_csv")), None)
        explicit_mobility = bool(
            request.trip_legs_csv and request.poi_csv
            and Path(request.trip_legs_csv).is_file() and Path(request.poi_csv).is_file()
        )
        if explicit_mobility:
            job = context.operations.queue_triangle(context.scenario, request)
        elif mobility is not None:
            if not request.trip_legs_csv or not request.poi_csv:
                request = request.model_copy(update={"trip_legs_csv": mobility.paths["legs"], "poi_csv": mobility.paths["poi_csv"]})
            job = context.operations.queue_triangle(context.scenario, request)
        else:
            job = context.operations.queue_mobility_and_triangle(context.scenario, request, population_limit=10_000)
        context.store.save(context.scenario)
        return SpecialistResult(
            summary="Queued the plan-triangle optimizer; it will preserve the existing candidate and map artifact formats and will not choose a policy.",
            job_ids=[job.id] if hasattr(job, "id") else [], next_state={"job_status": getattr(job, "status", "queued")},
        )

    def import_frontier(self, context: AgentContext, path: str | Path, *, source: str) -> SpecialistResult:
        self._guard("optimization", "import_frontier", context, write=True)
        self.require_valid_study(context)
        candidates = import_frontier_csv(context.scenario, Path(path), source=source)
        context.store.save(context.scenario)
        return SpecialistResult(
            summary=f"Imported {len(candidates)} selectable {source} candidates without selecting one.",
            artifact_ids=sorted({candidate.artifact_id for candidate in candidates if candidate.artifact_id}),
            next_state={"candidate_ids": [candidate.id for candidate in candidates]},
        )

    def select_candidate(self, context: AgentContext, candidate_id: str, *, specialist: str = "results_context") -> SpecialistResult:
        self._guard(specialist, "select_candidate", context, write=True)
        candidate = context.scenario.select_candidate(candidate_id)
        context.store.save(context.scenario)
        return SpecialistResult(
            summary=f"Selected candidate: {candidate.id}. No routing or simulation was started.",
            next_state={"selected_candidate_id": candidate.id},
        )

    def route(self, context: AgentContext, request: RouteRequest | None = None, *, van_count: int | None = None) -> SpecialistResult:
        self._guard("routing", "route", context, write=True)
        self.require_valid_study(context)
        if context.scenario.selected_candidate_id is None:
            raise SpecialistToolError(ToolFailure(code="candidate_required", message="Select a candidate explicitly before routing."))
        if request is None and demo_cache_enabled():
            cached = reuse_route(context.scenario, context.store, context.scenario.selected_candidate_id,
                                 van_count=van_count, horizon_days=context.scenario.request.planning_horizon_days)
            if cached is not None:
                context.store.save(context.scenario)
                return SpecialistResult(
                    summary=f"Reused the saved route plan for {context.scenario.selected_candidate_id}; status {cached.summary.get('solver_status', 'unknown')}, {cached.summary.get('fleet')} vans, {cached.summary.get('horizon_days')} days. Original schedule dates are retained; no routing job was run.",
                    artifact_ids=[cached.id], next_state={"demo_cache": True},
                )
        if request is not None:
            job = context.operations.queue_route(context.scenario, request)
        elif van_count is None:
            job = context.operations.queue_default_route(context.scenario)
        else:
            job = context.operations.queue_default_route(context.scenario, van_count=van_count)
        context.store.save(context.scenario)
        return SpecialistResult(
            summary=f"Queued routing for the explicitly selected candidate {context.scenario.selected_candidate_id}.",
            job_ids=[job.id] if hasattr(job, "id") else [], next_state={"job_status": getattr(job, "status", "queued")},
        )

    def train_behavior(self, context: AgentContext, *, population_csv: str, output_dir: str,
                       campaign_horizon_days: int = 30, seed: int = 0) -> SpecialistResult:
        self._guard("abm", "train_behavior", context, write=True)
        self.require_valid_study(context)
        if not Path(population_csv).is_file():
            raise SpecialistToolError(ToolFailure(code="missing_population", message="Behavior training requires a prepared population CSV."))
        job = context.operations.queue_behavior_training(
            context.scenario, population_csv=population_csv, output_dir=output_dir,
            campaign_horizon_days=campaign_horizon_days, seed=seed,
        )
        context.store.save(context.scenario)
        return SpecialistResult(summary="Queued synthetic behavior-model training.", job_ids=[job.id] if hasattr(job, "id") else [])

    def link_abm(self, context: AgentContext, behavior_model_path: str | Path) -> SpecialistResult:
        self._guard("abm", "link_abm", context, write=True)
        self.require_valid_study(context)
        request_path = context.operations.link_abm(context.scenario, behavior_model_path)
        context.store.save(context.scenario)
        return SpecialistResult(
            summary=f"Linked the Bayesian proxy and wrote {request_path}; review capacities before simulation. Results remain synthetic behavioral scenarios.",
            artifact_ids=[artifact.id for artifact in context.scenario.artifacts.values() if artifact.kind == "abm_uptake_request"],
            next_state={"request_path": str(request_path)},
        )

    def simulate_uptake(self, context: AgentContext, request: UptakeRequest) -> SpecialistResult:
        self._guard("abm", "simulate_uptake", context, write=True)
        self.require_valid_study(context)
        if context.scenario.selected_candidate_id is None:
            raise SpecialistToolError(ToolFailure(code="candidate_required", message="Select a candidate before uptake simulation."))
        if not Path(request.behavior_model_path).is_file():
            raise SpecialistToolError(ToolFailure(code="behavior_model_required", message="A saved behavior model is required before uptake simulation."))
        cached = reuse_simulation(context.scenario, context.store, request, "uptake_simulation")
        if cached is not None:
            context.store.save(context.scenario)
            return SpecialistResult(summary="Reused the matching saved synthetic uptake simulation, site rankings, demographic results and animation; no simulation job was run.",
                                    artifact_ids=[cached.id], next_state={"demo_cache": True})
        job = context.operations.queue_uptake(context.scenario, request)
        context.store.save(context.scenario)
        return SpecialistResult(
            summary="Queued the synthetic uptake simulation; results remain relative modeled scenarios, not observed forecasts.",
            job_ids=[job.id] if hasattr(job, "id") else [], next_state={"job_status": getattr(job, "status", "queued")},
        )

    def compare_infection(self, context: AgentContext, request: UptakeRequest) -> SpecialistResult:
        self._guard("abm", "compare_infection", context, write=True)
        self.require_valid_study(context)
        cached = reuse_simulation(context.scenario, context.store, request, "infection_comparison")
        if cached is not None:
            context.store.save(context.scenario)
            return SpecialistResult(summary="Reused the matching saved five-seed paired with-plan/without-plan infection comparison; no simulation job was run.",
                                    artifact_ids=[cached.id], next_state={"demo_cache": True})
        job = context.operations.queue_infection_comparison(context.scenario, request)
        context.store.save(context.scenario)
        return SpecialistResult(summary="Queued matched with-plan and without-plan SEIRD simulations.", job_ids=[job.id])

    def inspect(self, context: AgentContext, view: str = "status") -> SpecialistResult:
        self._guard("results_context", "inspect", context)
        scenario = context.scenario
        if view == "candidates":
            return SpecialistResult(summary=candidate_table(scenario), artifact_ids=[c.artifact_id for c in scenario.candidates.values() if c.artifact_id])
        if view == "artifacts":
            text = "\n".join(f"{a.id} | {a.kind} | {a.producer} | {a.paths}" for a in scenario.artifacts.values()) or "No artifacts."
        elif view == "jobs":
            text = "\n".join(f"{j.id} | {j.kind} | {j.status} | {j.message}" for j in scenario.jobs.values()) or "No jobs."
        else:
            text = (f"Scenario: {scenario.scenario_id}\nSelected candidate: {scenario.selected_candidate_id or '(none)'}\n"
                    f"Artifacts: {len(scenario.artifacts)}\nCandidates: {len(scenario.candidates)}\nJobs: {len(scenario.jobs)}")
        return SpecialistResult(summary=text)

    def cancel(self, context: AgentContext, job_id: str) -> SpecialistResult:
        self._guard("results_context", "cancel", context, write=True)
        job = context.jobs.cancel(context.scenario, job_id)
        return SpecialistResult(summary=f"Cancelled {job.kind} job {job.id}.", next_state={"job_status": job.status})


def result_from_error(exc: Exception, *, prefix: str) -> SpecialistResult:
    if isinstance(exc, SpecialistToolError):
        failure = exc.failure
    else:
        failure = ToolFailure(
            code="tool_failed", message="The requested operation could not be completed.",
            diagnostic=f"{type(exc).__name__}: {exc}", retryable=True,
        )
    return SpecialistResult(
        summary=prefix,
        blockers=[failure.message],
        provenance=[{"error_code": failure.code, "diagnostic": failure.diagnostic or ""}],
        next_state={"retryable": failure.retryable},
    )
