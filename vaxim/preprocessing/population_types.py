"""Internal population records shared by fitting and assignment stages."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping

class PopulationGenerationError(RuntimeError):
    """Raised when the available inputs cannot produce a population."""

@dataclass(frozen=True)
class _SurveyDonor:
    source_id: object
    profile: tuple[str, str, str, str, str]
    raw: Mapping[str, object]

@dataclass(frozen=True, slots=True)
class _PumsDonor:
    serial_number: str
    sex: str
    age_group: str
    role: str
    is_worker: bool
    is_student: bool
    school_level: str
    health_insured: bool
    weight: float

@dataclass(frozen=True, slots=True)
class _ResidentialBuilding:
    home_id: str
    longitude: float
    latitude: float
    unit_capacity: int = 1
    source: str = "osm_residential_unit"

@dataclass(slots=True)
class _SyntheticAgent:
    agent_id: int
    tract_geoid: str
    donor: _SurveyDonor
    pums_serial_number: str = ""
    pums_health_insured: bool = False
    is_worker: bool = False
    is_student: bool = False
    school_level: str = ""
    role: str = ""
    household_income: str = ""
    household_id: str = ""
    home_id: str = ""
    home_source: str = ""
    home_latitude: float | None = None
    home_longitude: float | None = None
    work_id: str = ""
    work_assignment_source: str = ""
    health_insured: int = 0
    vaccinated: int = 0
