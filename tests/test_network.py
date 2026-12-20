from __future__ import annotations

from pathlib import Path
from urllib.error import HTTPError
from unittest.mock import patch

import pytest

from vaxim.network import ExternalServiceUnavailable, resilient_call


def test_success_is_persisted_under_a_stable_request_hash(tmp_path: Path) -> None:
    result = resilient_call(
        service="test", operation="read", fingerprint={"query": "Hinds"},
        providers=(("primary", lambda: {"ok": True}),), cache_root=tmp_path,
    )
    assert result.value == {"ok": True}
    assert not result.cached
    cached = resilient_call(
        service="test", operation="read", fingerprint={"query": "Hinds"},
        providers=(("primary", lambda: (_ for _ in ()).throw(TimeoutError("offline"))),), cache_root=tmp_path,
    )
    assert cached.cached
    assert cached.value == {"ok": True}
    assert len(list(tmp_path.rglob("*.json"))) == 1


def test_rate_limit_fails_over_without_repeating_primary(tmp_path: Path) -> None:
    calls: list[str] = []
    limited = HTTPError("https://primary.test", 429, "Too Many Requests", None, None)
    result = resilient_call(
        service="test-rate", operation="read", fingerprint="request",
        providers=(("primary", lambda: (calls.append("primary"), (_ for _ in ()).throw(limited))[1]), ("backup", lambda: (calls.append("backup"), {"source": "backup"})[1])),
        cache_root=tmp_path,
    )
    assert calls == ["primary", "backup"]
    assert result.source == "backup"


def test_transient_failure_uses_jittered_retry(tmp_path: Path) -> None:
    calls = 0
    def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise TimeoutError("temporary")
        return "ok"
    with patch("vaxim.network.time.sleep") as sleep, patch("vaxim.network.random.uniform", return_value=0.25) as uniform:
        result = resilient_call(service="test-retry", operation="read", fingerprint="request", providers=(("primary", flaky),), cache_root=tmp_path)
    assert result.value == "ok"
    assert calls == 3
    assert sleep.call_count == 2
    assert uniform.call_args_list[0].args == (0.0, 1)
    assert uniform.call_args_list[1].args == (0.0, 2)


def test_terminal_failure_does_not_retry_or_fan_out_by_default(tmp_path: Path) -> None:
    calls: list[str] = []
    with pytest.raises(ExternalServiceUnavailable):
        resilient_call(
            service="test-terminal", operation="read", fingerprint="request",
            providers=(("primary", lambda: (calls.append("primary"), (_ for _ in ()).throw(ValueError("bad payload")))[1]), ("backup", lambda: (calls.append("backup"), "unexpected")[1])),
            cache_root=tmp_path,
        )
    assert calls == ["primary"]


def test_no_cache_raises_structured_unavailable(tmp_path: Path) -> None:
    with pytest.raises(ExternalServiceUnavailable, match="test-miss/read"):
        resilient_call(service="test-miss", operation="read", fingerprint="request", providers=(("primary", lambda: (_ for _ in ()).throw(TimeoutError("offline"))),), cache_root=tmp_path)


def test_cache_can_be_disabled_for_model_and_search_calls(tmp_path: Path) -> None:
    result = resilient_call(
        service="llm", operation="text", fingerprint={"prompt": "private"},
        providers=(("primary", lambda: "response"),), cache_root=tmp_path, cache=False,
    )
    assert result.value == "response"
    assert list(tmp_path.rglob("*.json")) == []
