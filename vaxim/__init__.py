"""Vaxim utilities."""

from typing import Any


__all__ = [
    "DatasetDownloader",
    "DownloadError",
    "PopulationGenerationError",
    "SyntheticPopulationGenerator",
    "Depot",
    "VaccinationStop",
    "RoutingOptions",
    "RoutingPlan",
    "RoutingError",
    "NoPathError",
    "RoadGraph",
    "load_road_graph",
    "plan_routes",
    "shortest_path",
]


def __getattr__(name: str) -> Any:
    """Load population-generation classes lazily for clean module execution."""

    if name in {"DatasetDownloader", "DownloadError"}:
        from .preprocessing import data_downloader
        return getattr(data_downloader, name)
    if name in {"PopulationGenerationError", "SyntheticPopulationGenerator"}:
        from .preprocessing.population_generator import (
            PopulationGenerationError,
            SyntheticPopulationGenerator,
        )

        return {
            "PopulationGenerationError": PopulationGenerationError,
            "SyntheticPopulationGenerator": SyntheticPopulationGenerator,
        }[name]
    if name in {"Depot", "VaccinationStop", "RoutingOptions", "RoutingPlan", "RoutingError", "NoPathError", "RoadGraph", "load_road_graph", "plan_routes", "shortest_path"}:
        from . import routing
        return getattr(routing, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
