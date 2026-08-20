"""Typed contracts for replaceable deployment-stage implementations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .gemini import StructuredLLM
from .models import DeploymentPlan, DeploymentRequest, EpidemiologyBrief, SimulationResult


Researcher = Callable[[DeploymentRequest], EpidemiologyBrief]
Optimizer = Callable[[DeploymentRequest, EpidemiologyBrief, Path], list[DeploymentPlan]]
Simulator = Callable[[DeploymentPlan, DeploymentRequest, EpidemiologyBrief, Path], SimulationResult]
DatasetLoader = Callable[[DeploymentRequest], Path]


@dataclass(frozen=True)
class DeploymentServices:
    """Adapters that provide domain work to the tool-calling workflow."""

    llm: StructuredLLM
    research: Researcher
    load_population: DatasetLoader
    optimizer: Optimizer
    simulate: Simulator
