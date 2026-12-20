"""Validation tools used by the deployment workflow.

Credential lookup is deliberately lazy: importing the chatbot must not fail on
machines that have not yet configured the optional WHO ICD credentials.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import requests
from vaxim.network import ExternalServiceUnavailable, resilient_call


# Compact, source-linked facts for diseases Vaxim can safely classify without
# treating an LLM answer as medical evidence. More diseases can be added with
# a cited source as the terminal expands.
VACCINE_FACTS = {
    "measles": {"infectious": True, "has_vaccine": True, "source": "https://www.cdc.gov/measles/vaccines/index.html"},
    "hiv": {"infectious": True, "has_vaccine": False, "source": "https://www.cdc.gov/hiv/about/index.html"},
    "influenza": {"infectious": True, "has_vaccine": True, "source": "https://www.cdc.gov/flu/vaccines/index.html"},
    "flu": {"infectious": True, "has_vaccine": True, "source": "https://www.cdc.gov/flu/vaccines/index.html"},
    "covid": {"infectious": True, "has_vaccine": True, "source": "https://www.cdc.gov/covid/vaccines/index.html"},
    "covid-19": {"infectious": True, "has_vaccine": True, "source": "https://www.cdc.gov/covid/vaccines/index.html"},
    "mumps": {"infectious": True, "has_vaccine": True, "source": "https://www.cdc.gov/mumps/vaccines/index.html"},
    "pertussis": {"infectious": True, "has_vaccine": True, "source": "https://www.cdc.gov/pertussis/vaccines/index.html"},
}
STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}


@lru_cache(maxsize=128)
def _us_place_exists(place: str, state: str) -> bool:
    """Validate a county/city through the public OpenStreetMap geocoder."""

    state_name = STATE_NAMES.get(state.upper(), state)
    params = {"q": f"{place}, {state_name}, United States", "format": "jsonv2", "limit": 5}
    def invoke() -> list[dict[str, Any]]:
        response = requests.get("https://nominatim.openstreetmap.org/search", params=params, headers={"User-Agent": "Vaxim-study-validation/1.0"}, timeout=5)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list):
            raise ValueError("Nominatim returned a non-list payload")
        return payload
    response = resilient_call(
        service="nominatim", operation="place-search", fingerprint={"place": place, "state": state_name},
        providers=(("nominatim", invoke),), on_notice=lambda _message: None, cache=False,
    ).value
    return any(
        item.get("name", "").casefold() == place.casefold()
        and state_name.casefold() in item.get("display_name", "").casefold()
        for item in response
    )


def _cached_county_exists(place: str, state: str) -> bool:
    """Return whether the local Vaxim cache already identifies this county.

    Nominatim is the primary authority, but a network outage must not turn a
    county whose Census/OSM inputs are already present into an invalid place.
    The cache names are produced from an explicit county/state request, so they
    are sufficient local evidence for this narrowly scoped offline fallback.
    """

    if not re.fullmatch(r"[A-Za-z][A-Za-z .'-]*County", place.strip(), re.I):
        return False
    if state.upper() not in STATE_NAMES:
        return False
    county_key = re.sub(r"[^a-z0-9]+", "_", place.casefold()).strip("_")
    state_key = state.upper()
    data_root = Path("data")
    patterns = (
        f"{county_key}_{state_key}_tracts.geojson",
        f"{county_key}_{state_key}_boundary.json",
        f"{county_key}_{state_key}_synthetic_population.csv",
    )
    wanted = {name.casefold() for name in patterns}
    return any(path.name.casefold() in wanted and path.is_file() for path in data_root.rglob("*"))


def _cached_boundary_exists(place: str, state: str) -> bool:
    """Use exact OSM boundary records in the opt-in cached demonstration."""
    from .demo_cache import enabled
    if not enabled() or state.upper() not in STATE_NAMES:
        return False
    key = re.sub(r"[^\w]+", "_", f"{place}_{state.upper()}").strip("_")
    path = Path("data/web/osm") / f"{key}_boundary.json"
    if not path.is_file():
        return False
    try:
        import json
        records = json.loads(path.read_text(encoding="utf-8"))
        return any(item.get("name", "").casefold() == place.casefold()
                   and item.get("addresstype") in {"city", "county"}
                   and STATE_NAMES[state.upper()].casefold() in item.get("display_name", "").casefold()
                   and item.get("geojson") for item in records)
    except (OSError, ValueError, TypeError, AttributeError):
        return False


class VaccineEligibilityChecker:
    """Validate infectious diseases and check whether preventive vaccine exists."""

    def __init__(self) -> None:
        self._token: str | None = None
        self._release: str | None = None

    def _headers(self) -> dict[str, str]:
        if self._token is None:
            client_id = os.getenv("ICD_CLIENT_ID")
            client_secret = os.getenv("ICD_CLIENT_SECRET")
            if not client_id or not client_secret:
                raise RuntimeError(
                    "ICD_CLIENT_ID and ICD_CLIENT_SECRET are required to validate "
                    "an infectious disease with WHO ICD-11."
                )
            def token_request() -> str:
                response = requests.post("https://icdaccessmanagement.who.int/connect/token", data={"client_id": client_id, "client_secret": client_secret, "scope": "icdapi_access", "grant_type": "client_credentials"}, timeout=15)
                response.raise_for_status()
                return str(response.json()["access_token"])
            # OAuth credentials and token responses are deliberately never cached.
            self._token = resilient_call(service="who-icd", operation="token", fingerprint={"client_id_present": True}, providers=(("who", token_request),), cache=False).value
        return {
            "Authorization": f"Bearer {self._token}",
            "API-Version": "v2",
            "Accept-Language": "en",
            "Accept": "application/json",
        }

    def _latest_release(self) -> str:
        if self._release is None:
            def invoke() -> str:
                response = requests.get("https://id.who.int/icd/release/11/mms", headers=self._headers(), timeout=15)
                response.raise_for_status()
                return response.json()["latestRelease"].rstrip("/").rsplit("/", 2)[-2]
            self._release = resilient_call(service="who-icd", operation="latest-release", fingerprint={"release": "11/mms"}, providers=(("who", invoke),), cache=False).value
        return self._release

    def is_infectious_disease(self, disease: str) -> bool:
        """Return whether WHO ICD-11 classifies ``disease`` in chapter 01."""
        disease = disease.strip()
        # Preserve the prior useful fast path for an already supplied ICD code.
        if len(disease) >= 2 and disease[0] == "1" and disease[1].isalpha():
            return True
        release = self._latest_release()
        def invoke() -> list[dict[str, Any]]:
            response = requests.get(f"https://id.who.int/icd/release/11/{release}/mms/search", headers=self._headers(), params={"q": disease, "flatResults": "true", "medicalCodingMode": "true", "useFlexisearch": "true"}, timeout=15)
            response.raise_for_status()
            payload = response.json().get("destinationEntities", [])
            if not isinstance(payload, list):
                raise ValueError("WHO ICD search returned an invalid payload")
            return payload
        matches = resilient_call(service="who-icd", operation="disease-search", fingerprint={"release": release, "disease": disease}, providers=(("who", invoke),), cache=False).value
        return any(match.get("chapter") == "01" for match in matches)

    def validate_location(self, city: str, state: str) -> bool:
        """Validate a US city/state pair without creating an import-time dependency."""
        # City is a user-facing disambiguation suffix; geocoders normally call
        # Riverside City simply Riverside. Keep the canonical scenario/cache key.
        city = re.sub(r"\s+City$", "", city, flags=re.I)
        if _cached_boundary_exists(city, state):
            return True
        try:
            return _us_place_exists(city, state)
        except (requests.RequestException, ExternalServiceUnavailable):
            # County records are not represented by uszipcode's city search.
            # Use Vaxim's existing Census/OSM-derived inputs before trying that
            # city-only fallback.
            if re.fullmatch(r"[A-Za-z][A-Za-z .'-]*County", city.strip(), re.I):
                return _cached_county_exists(city, state)
        # The existing ZIP-code database remains a last local fallback for
        # installations without network access.
        try:
            from uszipcode import SearchEngine

            return bool(SearchEngine().by_city_and_state(city=city, state=state))
        except ValueError:
            return False

    def ambiguous_location(self, place: str, state: str) -> bool:
        """Whether an unqualified place names both a city and a county."""

        if re.search(r"\b(?:County|City)$", place.strip(), re.I):
            return False
        county = f"{place} County"
        if _cached_county_exists(county, state):
            # An explicit county cache plus a valid city is enough to avoid
            # silently choosing the city when the geocoder is unavailable.
            return self.validate_location(place, state)
        try:
            return _us_place_exists(place, state) and _us_place_exists(county, state)
        except (requests.RequestException, ExternalServiceUnavailable):
            return False

    def vaccine_fact(self, disease: str) -> dict[str, Any] | None:
        """Return a cited, deterministic infectiousness/vaccine fact when known."""

        normalized = disease.strip().casefold()
        if normalized == "human immunodeficiency virus":
            normalized = "hiv"
        fact = VACCINE_FACTS.get(normalized)
        return {"disease": normalized, **fact} if fact else None
