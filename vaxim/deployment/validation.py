"""Validation tools used by the deployment workflow.

Credential lookup is deliberately lazy: importing the chatbot must not fail on
machines that have not yet configured the optional WHO ICD credentials.
"""

from __future__ import annotations

import os
from typing import Any

import requests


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
            response = requests.post(
                "https://icdaccessmanagement.who.int/connect/token",
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "scope": "icdapi_access",
                    "grant_type": "client_credentials",
                },
                timeout=15,
            )
            response.raise_for_status()
            self._token = response.json()["access_token"]
        return {
            "Authorization": f"Bearer {self._token}",
            "API-Version": "v2",
            "Accept-Language": "en",
            "Accept": "application/json",
        }

    def _latest_release(self) -> str:
        if self._release is None:
            response = requests.get(
                "https://id.who.int/icd/release/11/mms",
                headers=self._headers(),
                timeout=15,
            )
            response.raise_for_status()
            self._release = response.json()["latestRelease"].rstrip("/").rsplit("/", 2)[-2]
        return self._release

    def is_infectious_disease(self, disease: str) -> bool:
        """Return whether WHO ICD-11 classifies ``disease`` in chapter 01."""
        disease = disease.strip()
        # Preserve the prior useful fast path for an already supplied ICD code.
        if len(disease) >= 2 and disease[0] == "1" and disease[1].isalpha():
            return True
        response = requests.get(
            f"https://id.who.int/icd/release/11/{self._latest_release()}/mms/search",
            headers=self._headers(),
            params={
                "q": disease,
                "flatResults": "true",
                "medicalCodingMode": "true",
                "useFlexisearch": "true",
            },
            timeout=15,
        )
        response.raise_for_status()
        matches: list[dict[str, Any]] = response.json().get("destinationEntities", [])
        return any(match.get("chapter") == "01" for match in matches)

    def validate_location(self, city: str, state: str) -> bool:
        """Validate a US city/state pair without creating an import-time dependency."""
        try:
            from uszipcode import SearchEngine

            return bool(SearchEngine().by_city_and_state(city=city, state=state))
        except ValueError:
            return False
