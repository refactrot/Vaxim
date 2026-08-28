"""Need-based, non-generative mobility and disease simulation for Vaxim."""

from .decision_maker import shelter_in_place, vaccinate
from .model import Agent, Building, Leg, NeedScheduler, zipf_weights
from .sampling import representative_agent_ids

__all__ = [
    "Agent", "Building", "Leg", "NeedScheduler", "load_config", "run_simulation",
    "VaccinationOutlet", "VaccinationBehaviorModel", "train_vaccination_behavior",
    "load_vaccination_behavior", "simulate_vaccination_uptake",
    "shelter_in_place", "vaccinate", "zipf_weights", "generate_webgl_visualization", "representative_agent_ids",
]


def __getattr__(name: str):
    """Lazily load the optional viewer entry point without affecting its CLI."""
    if name == "generate_webgl_visualization":
        from . import visualization
        return getattr(visualization, name)
    if name in {"load_config", "run_simulation"}:
        from . import runner
        return getattr(runner, name)
    if name in {"VaccinationOutlet", "VaccinationBehaviorModel", "train_vaccination_behavior", "load_vaccination_behavior", "simulate_vaccination_uptake"}:
        from . import vaccination
        return getattr(vaccination, name)
    raise AttributeError(name)
