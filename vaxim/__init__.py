"""Vaxim utilities."""

from typing import Any

from .preprocessing.data_downloader import DatasetDownloader, DownloadError

__all__ = [
    "DatasetDownloader",
    "DownloadError",
    "PopulationGenerationError",
    "SyntheticPopulationGenerator",
]


def __getattr__(name: str) -> Any:
    """Load population-generation classes lazily for clean module execution."""

    if name in {"PopulationGenerationError", "SyntheticPopulationGenerator"}:
        from .preprocessing.population_generator import (
            PopulationGenerationError,
            SyntheticPopulationGenerator,
        )

        return {
            "PopulationGenerationError": PopulationGenerationError,
            "SyntheticPopulationGenerator": SyntheticPopulationGenerator,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
