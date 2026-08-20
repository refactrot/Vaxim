"""Small, serializable contracts between deployment workflow stages."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class DeploymentRequest(BaseModel):
    """Inputs collected from the user before any expensive work begins."""

    city: str | None = None
    state: str | None = Field(default=None, description="Two-letter US state code")
    outbreak: str | None = None
    mobile_units: int | None = Field(default=None, ge=0)
    major_supplier: str | None = None
    equity_weight: float | None = Field(default=None, ge=0, le=1)
    planning_horizon_days: int = Field(default=30, ge=1, le=365)
    population_sample_size: int | None = Field(default=25_000, ge=100)
    notes: str | None = None

    @model_validator(mode="after")
    def normalize(self) -> "DeploymentRequest":
        if self.city:
            self.city = self.city.strip()
        if self.state:
            self.state = self.state.strip().upper()
        if self.outbreak:
            self.outbreak = self.outbreak.strip()
        return self

    def missing_required_fields(self) -> list[str]:
        required = ("city", "state", "outbreak", "mobile_units", "equity_weight")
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


class SimulationResult(BaseModel):
    plan_id: str
    metrics: dict[str, float | int | str] = Field(default_factory=dict)
    demographic_impacts: dict[str, Any] = Field(default_factory=dict)
    caveats: list[str] = Field(default_factory=list)


class DeploymentReport(BaseModel):
    """Structured wrapper for the report agent's Markdown output."""

    report: str = Field(description="Concise decision report in Markdown")
