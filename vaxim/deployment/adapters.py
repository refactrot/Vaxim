"""Ready-to-customize adapters that connect the workflow to Vaxim data code."""

from __future__ import annotations

from pathlib import Path

from .models import DeploymentPlan, DeploymentRequest, EpidemiologyBrief, SimulationResult
from .optimizer import optimize_vaccination


def vaxim_population_loader(data_dir: str | Path = "data"):
    """Return a loader that downloads Vaxim inputs then creates a population CSV.

    Use this only after setting ``CENSUS_API_KEY``. For an interactive product,
    put this long-running function behind a job queue and have the ABM adapter
    consume its completed output path.
    """
    from vaxim import DatasetDownloader, SyntheticPopulationGenerator

    root = Path(data_dir)

    def load(request: DeploymentRequest) -> Path:
        assert request.city and request.state
        DatasetDownloader(data_dir=root).download_all(
            county=request.city, state=request.state, include_osm=False,
            include_osm_activity=False, include_overture=True,
        )
        return SyntheticPopulationGenerator(data_dir=root).generate(
            request.city,
            request.state,
            population=request.population_sample_size,
        )

    return load


def development_optimizer(
    request: DeploymentRequest,
    _epidemiology: EpidemiologyBrief,
    _population_path: Path,
) -> list[DeploymentPlan]:
    """Return non-operational placeholder scenarios for pipeline testing only.

    This deliberately does *not* select real facilities, census tracts, or
    routes. Replace it with the spatial optimizer before using results for a
    real vaccination deployment decision.
    """
    plans = [
        DeploymentPlan(
            id="development-long-term",
            strategy="long_term",
            title="Development placeholder: long-term hub",
            rationale="Tests the long-term-hub branch; no site was selected.",
        ),
        DeploymentPlan(
            id="development-mobile",
            strategy="mobile_route",
            title="Development placeholder: mobile outreach",
            rationale=(
                f"Tests a {request.mobile_units}-unit mobile branch; no route was calculated."
            ),
        ),
    ]
    return plans


def production_optimizer(
    request: DeploymentRequest,
    epidemiology: EpidemiologyBrief,
    population_path: Path,
) -> list[DeploymentPlan]:
    """Create auditable robust vaccination candidates.

    Supply ``request.optimizer_data_path`` with a cached public-data or local
    inventory JSON to enable permanent and temporary-site decisions.  Without an
    inventory, the optimizer will only use synthetic demand and mobile capacity;
    it never invents clinic capacity.
    """
    return optimize_vaccination(request, epidemiology, population_path)


def development_simulator(
    plan: DeploymentPlan,
    _request: DeploymentRequest,
    _epidemiology: EpidemiologyBrief,
    _population_path: Path,
) -> SimulationResult:
    """Return an explicitly non-evidentiary ABM result for pipeline testing."""
    return SimulationResult(
        plan_id=plan.id,
        metrics={"simulation_status": "not_run"},
        demographic_impacts={"status": "No ABM has been implemented for this scenario."},
        caveats=[
            "Development placeholder only: no transmission or vaccination simulation was run.",
            "Do not use this result to select a vaccination site or route.",
        ],
    )
