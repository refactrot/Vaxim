"""Modular, tool-calling orchestration for city vaccination deployment planning."""

from __future__ import annotations

from .checkpoints import WorkflowRunStore
from .gemini import GeminiLLM
from .models import DeploymentPlan, DeploymentReport, DeploymentRequest, EpidemiologyBrief
from .research import GeminiGroundedResearcher
from .services import DeploymentServices
from .visualizations import (
    generate_all_optimizer_maps,
    generate_abm_uptake_map, generate_nhts_mobility_validation,
    generate_epsilon_triangle_map,
    generate_optimizer_map,
    generate_optimizer_slider_map,
    generate_optimizer_visualizations,
    generate_pareto_frontier_plot,
    generate_split_fleet_slider_map,
    generate_split_triangle_priority_plot,
    generate_split_triangle_radius_tradeoff_plot,
    generate_split_triangle_tradeoff_plots,
    generate_vaccination_route_map,
)
from .workflow_models import WorkflowRun
from .scenario import Artifact, BehaviorModelArtifact, JobRecord, PlacementCandidate, Scenario, ScenarioStore, SimulationArtifact
from .agents import AgentResult, MasterAgent
from .operations import MasterOperations, MobilityRequest, PopulationRequest, RouteRequest, TriangleRequest, UptakeRequest

_OPTIMIZER_EXPORTS = {
    "CampaignInput", "EpsilonTriangleProfile", "EpsilonTriangleResult", "MobileVaccinationOptimizer", "OptimizationError",
    "build_distance_lookup", "find_min_radius", "generate_pareto_frontier",
    "geodesic_distance_km", "load_client_activity_locations", "run_epsilon_triangle_frontier", "run_optimizer",
    "solve_set_cover", "write_epsilon_triangle_csv", "write_frontier_csv", "optimize_vaccination",
}
_ADAPTER_EXPORTS = {
    "development_optimizer", "development_simulator", "production_optimizer",
    "vaxim_population_loader",
}


def __getattr__(name: str):
    """Load optional optimizer/workflow integrations only when requested."""
    if name in _OPTIMIZER_EXPORTS:
        from . import optimizer
        return getattr(optimizer, name)
    if name in _ADAPTER_EXPORTS:
        from . import adapters
        return getattr(adapters, name)
    if name == "ToolCallingDeploymentWorkflow":
        from .workflow import ToolCallingDeploymentWorkflow
        return ToolCallingDeploymentWorkflow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DeploymentPlan", "DeploymentReport", "DeploymentRequest", "DeploymentServices",
    "EpidemiologyBrief", "GeminiLLM", "GeminiGroundedResearcher", "WorkflowRun",
    "WorkflowRunStore", "generate_abm_uptake_map", "generate_nhts_mobility_validation", "generate_epsilon_triangle_map", "generate_optimizer_map",
    "Artifact", "BehaviorModelArtifact", "JobRecord", "PlacementCandidate", "Scenario", "ScenarioStore", "SimulationArtifact", "AgentResult", "MasterAgent", "MasterOperations", "MobilityRequest", "PopulationRequest", "RouteRequest", "TriangleRequest", "UptakeRequest",
    "generate_all_optimizer_maps", "generate_optimizer_slider_map", "generate_optimizer_visualizations",
    "generate_pareto_frontier_plot", "generate_split_fleet_slider_map", "generate_split_triangle_priority_plot", "generate_split_triangle_radius_tradeoff_plot", "generate_split_triangle_tradeoff_plots", "generate_vaccination_route_map",
    *_OPTIMIZER_EXPORTS, *_ADAPTER_EXPORTS, "ToolCallingDeploymentWorkflow",
]
