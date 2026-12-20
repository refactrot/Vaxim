"""Shared, cache-aware resilience policy for Vaxim's outbound API calls.

This module deliberately keeps transport concerns separate from the domain
adapters.  Callers supply a small provider function and a JSON-safe cache key;
the policy owns retries, provider cooldowns, and durable fallback records.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar
from urllib.error import HTTPError, URLError


Value = TypeVar("Value")
# Persistent response caching is reserved for public datasets.  Deployment
# calls pass ``cache=False`` so prompts, model output, research, and searches
# never land on disk.
CACHE_ROOT = Path("data") / "web" / "api-cache"
DEFAULT_ATTEMPTS = 3
DEFAULT_CAPACITY_COOLDOWN_SECONDS = 300.0


class FailureKind(StrEnum):
    TRANSIENT = "transient"
    CAPACITY = "rate_or_capacity"
    TERMINAL = "terminal"


@dataclass(frozen=True)
class CachedCallResult:
    value: Any
    source: str
    cached: bool
    fetched_at: datetime


class ExternalServiceUnavailable(RuntimeError):
    """No provider succeeded and no validated cached response was available."""

    def __init__(self, service: str, operation: str, errors: Sequence[str]) -> None:
        super().__init__(
            f"{service}/{operation} is unavailable after trying configured providers: "
            + "; ".join(errors)
        )
        self.service, self.operation, self.errors = service, operation, tuple(errors)


_COOLDOWNS: dict[tuple[str, str], float] = {}
_COOLDOWN_LOCK = threading.Lock()


def _safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._") or "default"


def _canonical_fingerprint(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _fingerprint_digest(fingerprint: object) -> str:
    return hashlib.sha256(_canonical_fingerprint(fingerprint).encode("utf-8")).hexdigest()


def _cache_path(service: str, operation: str, fingerprint: object, root: Path = CACHE_ROOT) -> Path:
    digest = _fingerprint_digest(fingerprint)
    return root / _safe_component(service) / _safe_component(operation) / f"{digest}.json"


def _read_cache(service: str, operation: str, fingerprint: object, root: Path) -> CachedCallResult | None:
    path = _cache_path(service, operation, fingerprint, root)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        fetched_at = datetime.fromisoformat(payload["fetched_at"])
        if not isinstance(payload["source"], str) or "value" not in payload:
            return None
        return CachedCallResult(payload["value"], payload["source"], True, fetched_at)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _write_cache(service: str, operation: str, fingerprint: object, source: str, value: object, root: Path) -> CachedCallResult:
    # JSON serialization is both the durable format and a guard against storing
    # SDK response objects, exceptions, credentials, or incomplete streams.
    encoded_value = json.loads(json.dumps(value, default=_reject_non_json))
    fetched_at = datetime.now(timezone.utc)
    path = _cache_path(service, operation, fingerprint, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({
        "service": service,
        "operation": operation,
        "fingerprint_sha256": _fingerprint_digest(fingerprint),
        "source": source,
        "fetched_at": fetched_at.isoformat(),
        "value": encoded_value,
    }, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
    return CachedCallResult(encoded_value, source, False, fetched_at)


def _reject_non_json(value: object) -> object:
    raise TypeError(f"API cache only accepts JSON values, not {type(value).__name__}")


def _status_code(exc: Exception) -> int | None:
    for name in ("status_code", "status", "code"):
        value = getattr(exc, name, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    value = getattr(response, "status_code", None)
    if isinstance(value, int):
        return value
    return None


def _retry_after_seconds(exc: Exception) -> float | None:
    headers = getattr(exc, "headers", None)
    if headers is None:
        headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None and isinstance(exc, HTTPError):
        headers = exc.headers
    value = headers.get("Retry-After") if headers else None
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return None


def classify_failure(exc: Exception) -> tuple[FailureKind, float | None]:
    """Classify provider failures without exposing their request contents."""
    status, retry_after = _status_code(exc), _retry_after_seconds(exc)
    message = str(exc).casefold()
    capacity_words = ("rate limit", "too many requests", "resource exhausted", "quota", "model busy", "overload", "capacity", "currently unavailable")
    if status == 429 or retry_after is not None or any(word in message for word in capacity_words):
        return FailureKind.CAPACITY, retry_after
    if status in {408, 425, 500, 502, 503, 504} or isinstance(exc, (TimeoutError, ConnectionError, URLError)):
        return FailureKind.TRANSIENT, None
    name = type(exc).__name__.casefold()
    if "timeout" in name or "connection" in name or "network" in name:
        return FailureKind.TRANSIENT, None
    return FailureKind.TERMINAL, None


def _cooling_down(service: str, provider: str) -> bool:
    with _COOLDOWN_LOCK:
        return _COOLDOWNS.get((service, provider), 0.0) > time.monotonic()


def _set_cooldown(service: str, provider: str, seconds: float) -> None:
    with _COOLDOWN_LOCK:
        _COOLDOWNS[(service, provider)] = time.monotonic() + max(0.0, seconds)


def full_jitter_delay(attempt: int, *, cap_seconds: float = 4.0) -> float:
    """Return a bounded exponential delay with full jitter for retry ``attempt``."""
    if attempt < 1:
        raise ValueError("attempt must be at least one")
    return random.uniform(0.0, min(2 ** (attempt - 1), cap_seconds))


def resilient_call(
    *,
    service: str,
    operation: str,
    fingerprint: object,
    providers: Sequence[tuple[str, Callable[[], Value]]],
    validate: Callable[[Value], Value] | None = None,
    cache_root: Path = CACHE_ROOT,
    attempts: int = DEFAULT_ATTEMPTS,
    fallback_on_terminal: bool = False,
    on_notice: Callable[[str], None] | None = None,
    cache: bool = True,
) -> CachedCallResult:
    """Run equivalent providers, then return their matching durable cache.

    ``providers`` must be semantically interchangeable for the supplied
    operation.  Terminal failures do not fan out by default; callers can opt
    in only when an independent configured provider is safe to try.
    """
    if attempts < 1:
        raise ValueError("attempts must be at least one")
    errors: list[str] = []
    for provider, invoke in providers:
        if _cooling_down(service, provider):
            errors.append(f"{provider}: cooling down")
            continue
        terminal_failure = False
        for attempt in range(1, attempts + 1):
            try:
                value = invoke()
                if validate is not None:
                    value = validate(value)
                if cache:
                    return _write_cache(service, operation, fingerprint, provider, value, cache_root)
                return CachedCallResult(value, provider, False, datetime.now(timezone.utc))
            except Exception as exc:
                kind, retry_after = classify_failure(exc)
                errors.append(f"{provider}: {kind}")
                if kind is FailureKind.CAPACITY:
                    _set_cooldown(service, provider, retry_after or DEFAULT_CAPACITY_COOLDOWN_SECONDS)
                    break
                if kind is FailureKind.TERMINAL:
                    if not fallback_on_terminal:
                        terminal_failure = True
                    break
                if attempt == attempts:
                    break
                # Full jitter prevents concurrent Vaxim jobs from retrying at
                # the same instant. The cap preserves current short-job UX.
                time.sleep(full_jitter_delay(attempt))
        if terminal_failure:
            break
    cached = _read_cache(service, operation, fingerprint, cache_root) if cache else None
    if cached is not None:
        if on_notice is not None:
            on_notice(
                f"Using cached {service} {operation} from "
                f"{cached.fetched_at.astimezone(timezone.utc):%Y-%m-%d %H:%M UTC}."
            )
        return cached
    raise ExternalServiceUnavailable(service, operation, errors)
