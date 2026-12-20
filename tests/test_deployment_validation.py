from __future__ import annotations

import requests
import pytest

from vaxim.deployment.agents import MasterAgent, ValidationAgent
from vaxim.deployment.scenario import Scenario
from vaxim.deployment.validation import VaccineEligibilityChecker


@pytest.fixture(autouse=True)
def cached_county(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cached = tmp_path / "data" / "web" / "osm"
    cached.mkdir(parents=True)
    (cached / "Hinds_County_MS_boundary.json").write_text("{}", encoding="utf-8")


def test_known_cached_county_validates_when_geocoder_is_unavailable(monkeypatch) -> None:
    def unavailable(*_args, **_kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr("vaxim.deployment.validation._us_place_exists", unavailable)

    assert VaccineEligibilityChecker().validate_location("Hinds County", "MS") is True


def test_uncached_county_is_not_accepted_when_geocoder_is_unavailable(monkeypatch) -> None:
    def unavailable(*_args, **_kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr("vaxim.deployment.validation._us_place_exists", unavailable)

    assert VaccineEligibilityChecker().validate_location("Not A Real County", "MS") is False


def test_hinds_county_request_parses_and_validates_offline(monkeypatch) -> None:
    def unavailable(*_args, **_kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr("vaxim.deployment.validation._us_place_exists", unavailable)
    scenario = Scenario()
    message = "Can you help me create a vaccination plan for Hinds County, Mississippi?"
    MasterAgent().record_user_facts(message, scenario)

    result = ValidationAgent().handle(message, scenario)

    assert (scenario.request.city, scenario.request.state) == ("Hinds County", "MS")
    assert result.summary == "Validated Hinds County, MS as the county-level study area."


def test_riverside_city_county_ambiguity_uses_geocoder(monkeypatch) -> None:
    monkeypatch.setattr(
        "vaxim.deployment.validation._us_place_exists",
        lambda place, state: state == "CA" and place in {"Riverside", "Riverside County"},
    )

    checker = VaccineEligibilityChecker()
    assert checker.ambiguous_location("Riverside", "CA") is True
    assert checker.ambiguous_location("Riverside County", "CA") is False


def test_riverside_ambiguity_uses_county_cache_during_geocoder_outage(tmp_path, monkeypatch) -> None:
    cached = tmp_path / "data" / "web" / "osm"
    cached.mkdir(parents=True, exist_ok=True)
    (cached / "Riverside_County_CA_boundary.json").write_text("{}", encoding="utf-8")

    def unavailable(*_args, **_kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr("vaxim.deployment.validation._us_place_exists", unavailable)
    checker = VaccineEligibilityChecker()
    monkeypatch.setattr(checker, "validate_location", lambda place, state: (place, state) == ("Riverside", "CA"))

    assert checker.ambiguous_location("Riverside", "CA") is True
