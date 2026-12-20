"""Small, serializable contracts between deployment workflow stages."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class DeploymentRequest(BaseModel):
    """Inputs collected from the user before any expensive work begins."""

    city: str | None = None
    geography_scope: Literal["city", "county"] | None = None
    state: str | None = Field(default=None, description="Two-letter US state code")
    outbreak: str | None = None
    mobile_units: int | None = Field(
        default=None, ge=0,
        description="Optional fleet-size cap. Omit it to let the optimizer choose the smallest feasible fleet from the inventory.",
    )
    minimum_mobile_units: int = Field(
        default=1, ge=1,
        description="Minimum fleet size to consider when the optimizer selects the number of vans.",
    )
    major_supplier: str | None = None
    equity_weight: float = Field(default=0.5, ge=0, le=1)
    planning_horizon_days: int = Field(default=30, ge=1, le=365)
    population_sample_size: int | None = Field(default=25_000, ge=100)
    vaccine_name: str | None = None
    eligible_min_age: int = Field(default=0, ge=0, le=120)
    coverage_target: float = Field(default=0.7, ge=0, le=1)
    equity_floor: float | None = Field(default=None, ge=0, le=1)
    resource_budget: float | None = Field(default=None, ge=0)
    protected_groups: list[str] = Field(default_factory=list)
    optimizer_data_path: str | None = Field(
        default=None,
        description="Optional JSON inventory of approved sites, capacities, and demand-zone overrides.",
    )
    solver_time_limit_seconds: int = Field(default=60, ge=1, le=3600)
    solver_seed: int = Field(default=0, ge=0)
    campaign_start_date: str | None = Field(default=None, description="ISO date (YYYY-MM-DD) for mobile schedule dates")
    depot_ids: list[str] = Field(
        default_factory=list,
        description="User-designated hospital or logistics-depot IDs for mobile routes.",
    )
    required_stop_ids: list[str] = Field(
        default_factory=list,
        description="Candidate mobile-stop IDs that must be scheduled when operationally feasible.",
    )
    optional_stop_ids: list[str] = Field(default_factory=list)
    site_flexibility: Literal["all_eligible", "fixed_default_depots"] | None = None
    planning_emphasis: Literal["coverage", "mua", "resources"] | None = None
    desert_coverage_floor: float = Field(default=0.80, ge=0, le=1)
    maximum_equity_gap: float | None = Field(default=None, ge=0, le=1)
    maximum_resident_travel_minutes: int = Field(default=30, ge=1, le=240)
    maximum_stops_per_van_per_day: int = Field(default=3, ge=1, le=12)
    notes: str | None = None

    @model_validator(mode="after")
    def normalize(self) -> "DeploymentRequest":
        if self.city:
            self.city = self.city.strip()
        if self.state:
            self.state = self.state.strip().upper()
        if self.outbreak:
            self.outbreak = self.outbreak.strip()
        if self.vaccine_name:
            self.vaccine_name = self.vaccine_name.strip()
        if self.campaign_start_date:
            try:
                datetime.strptime(self.campaign_start_date, "%Y-%m-%d")
            except ValueError as exc:
                raise ValueError("campaign_start_date must use YYYY-MM-DD") from exc
        self.protected_groups = sorted({group.strip() for group in self.protected_groups if group.strip()})
        self.depot_ids = sorted({item.strip() for item in self.depot_ids if item.strip()})
        self.required_stop_ids = sorted({item.strip() for item in self.required_stop_ids if item.strip()})
        self.optional_stop_ids = sorted({item.strip() for item in self.optional_stop_ids if item.strip()})
        if self.mobile_units is not None and self.minimum_mobile_units > self.mobile_units:
            raise ValueError("minimum_mobile_units cannot exceed the mobile_units fleet cap")
        return self

    def missing_required_fields(self) -> list[str]:
        required = ("city", "state", "outbreak")
        return [field for field in required if getattr(self, field) is None]


class EvidenceSource(BaseModel):
    title: str
    url: str
    published_date: str | None = None


class EpidemiologyBrief(BaseModel):
    """Evidence returned by the research adapter; do not fabricate values."""

    disease: str
    city: str
    state: str
    prevalence_summary: str
    transmission_summary: str
    epidemic_phase: str
    parameters: dict[str, float | str] = Field(default_factory=dict)
    sources: list[EvidenceSource] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class DeploymentPlan(BaseModel):
    id: str
    strategy: Literal["long_term", "makeshift", "mobile_route", "hybrid"]
    title: str
    facility_ids: list[str] = Field(default_factory=list)
    route_geojson_path: str | None = None
    rationale: str
    optimizer_metrics: dict[str, float | int | str] = Field(default_factory=dict)
    permanent_allocations: list[dict[str, Any]] = Field(default_factory=list)
    temporary_schedule: list[dict[str, Any]] = Field(default_factory=list)
    mobile_schedule: list[dict[str, Any]] = Field(default_factory=list)
    assignments: list[dict[str, Any]] = Field(default_factory=list)
    objectives: dict[str, float] = Field(default_factory=dict)
    robust_metrics: dict[str, float | int | str] = Field(default_factory=dict)
    input_provenance: list[dict[str, str]] = Field(default_factory=list)
    feasibility_status: Literal["feasible", "heuristic_feasible", "requires_operational_validation", "blocked"] = "blocked"
    caveats: list[str] = Field(default_factory=list)


class SimulationResult(BaseModel):
    plan_id: str
    metrics: dict[str, float | int | str] = Field(default_factory=dict)
    demographic_impacts: dict[str, Any] = Field(default_factory=dict)
    caveats: list[str] = Field(default_factory=list)


class DeploymentReport(BaseModel):
    """Structured wrapper for the report agent's Markdown output."""

    report: str = Field(description="Concise decision report in Markdown")
