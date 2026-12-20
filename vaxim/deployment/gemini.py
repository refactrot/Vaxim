"""LLM adapters and lightweight REST helpers used by deployment tools."""

from __future__ import annotations

import json
import html
import logging
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import time
from contextvars import ContextVar
from typing import Callable, Protocol, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel
from vaxim.network import CachedCallResult, resilient_call, DEFAULT_ATTEMPTS, classify_failure, FailureKind
from .demo_cache import enabled as demo_cache_enabled


class StructuredLLM(Protocol):
    def structured(self, prompt: str, schema: type[BaseModel]) -> BaseModel: ...

    def text(self, prompt: str) -> str: ...


Schema = TypeVar("Schema", bound=BaseModel)
API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
OPENAI_API_ROOT = "https://api.openai.com/v1"
GROQ_MODEL_DEFAULT = "openai/gpt-oss-120b"
GEMINI_MODEL_DEFAULT = "gemini-3.6-flash"
OPENAI_MODEL_DEFAULT = "gpt-5-nano"
LLM_TIMEOUT_SECONDS = float(os.environ.get("VAXIM_LLM_TIMEOUT_SECONDS", "45"))
_CHAT_DEADLINE: ContextVar[float | None] = ContextVar("vaxim_chat_deadline", default=None)


def _llm_timeout_seconds() -> float:
    # Twelve chat calls across the six-turn demo must leave room for artifact
    # validation. Each of the three providers gets one six-second attempt.
    configured = float(os.environ.get("VAXIM_LLM_TIMEOUT_SECONDS", str(LLM_TIMEOUT_SECONDS)))
    timeout = min(configured, 6.0) if demo_cache_enabled() else configured
    deadline = _CHAT_DEADLINE.get()
    if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("The demonstration chat call reached its time budget.")
        timeout = min(timeout, remaining)
    return timeout


def log(*values: object) -> None:
    """Write diagnostics to stderr so model output remains pipeable."""
    print(*values, file=sys.stderr)


class _QuietGoogleAfcWarning:
    """Hide SDK advisory logs when Gemini is being used as a fallback."""

    def __enter__(self):
        self.logger = logging.getLogger("google_genai.models")
        self.level = self.logger.level
        self.logger.setLevel(logging.ERROR)

    def __exit__(self, *_exc: object) -> None:
        self.logger.setLevel(self.level)


def api_key() -> str:
    """Return the configured Groq key or fail with setup guidance."""
    key = os.environ.get("GROQ_API_KEY")
    if not key or key == "PASTE_YOUR_KEY_HERE":
        raise RuntimeError("No Groq API key configured. Set GROQ_API_KEY before using the deployment adapter.")
    return key


def _gemini_call(path: str, payload: dict) -> dict:
    """Call Gemini only after the primary Groq request has failed."""
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not gemini_key or gemini_key == "PASTE_YOUR_KEY_HERE":
        raise RuntimeError("No Gemini API key configured for fallback")
    request = urllib.request.Request(
        f"{API_ROOT}/{path}",
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=_llm_timeout_seconds() if demo_cache_enabled() else 90) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        error = RuntimeError(f"Gemini fallback returned HTTP {exc.code}: {body}")
        error.status_code = exc.code  # type: ignore[attr-defined]
        error.headers = exc.headers  # type: ignore[attr-defined]
        raise error from exc


def _openai_api_key() -> str:
    """Return the optional OpenAI fallback key without exposing its value."""
    key = os.environ.get("OPENAI_API_KEY")
    if not key or key == "PASTE_YOUR_KEY_HERE":
        raise RuntimeError("No OpenAI API key configured for fallback")
    return key


def _openai_response(prompt: str, schema: type[Schema] | None = None) -> str:
    """Make an uncached OpenAI Responses request for the final fallback tier."""
    payload: dict = {
        "model": os.environ.get("OPENAI_MODEL", OPENAI_MODEL_DEFAULT),
        "input": prompt,
        # Vaxim does not retain a prompt/model-output cache or a remote response state.
        "store": False,
        "max_output_tokens": 2048,
    }
    if schema is not None:
        payload["text"] = {"format": {
            "type": "json_schema",
            "name": "vaxim_structured_response",
            "schema": schema.model_json_schema(),
            "strict": False,
        }}
    request = urllib.request.Request(
        f"{OPENAI_API_ROOT}/responses",
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {_openai_api_key()}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=_llm_timeout_seconds()) as response:
            body = json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        error = RuntimeError(f"OpenAI fallback returned HTTP {exc.code}: {body}")
        error.status_code = exc.code  # type: ignore[attr-defined]
        error.headers = exc.headers  # type: ignore[attr-defined]
        raise error from exc
    # ``output_text`` is an SDK convenience field. The raw Responses API
    # returns message/output_text items, so collect those explicitly.
    text = body.get("output_text")
    if not isinstance(text, str):
        text = "".join(
            content.get("text", "")
            for output in body.get("output", [])
            if isinstance(output, dict)
            for content in output.get("content", [])
            if isinstance(content, dict) and content.get("type") == "output_text"
        )
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("OpenAI fallback returned an empty response")
    return text


def _groq_messages(payload: dict) -> list[dict]:
    """Translate the Gemini contents format used by chat.py to OpenAI format."""
    messages = []
    system = payload.get("systemInstruction", {}).get("parts", [])
    if system:
        messages.append({"role": "system", "content": "".join(part.get("text", "") for part in system)})

    tool_ids: dict[str, str] = {}
    call_number = 0
    for content in payload.get("contents", []):
        role = content.get("role", "user")
        parts = content.get("parts", [])
        text = "".join(part.get("text", "") for part in parts if "text" in part)
        function_calls = [part["functionCall"] for part in parts if "functionCall" in part]
        function_responses = [part["functionResponse"] for part in parts if "functionResponse" in part]
        if role == "model":
            tool_calls = []
            for function_call in function_calls:
                call_number += 1
                call_id = f"call_{call_number}"
                tool_ids[function_call["name"]] = call_id
                tool_calls.append({
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": function_call["name"],
                        "arguments": json.dumps(function_call.get("args", {})),
                    },
                })
            messages.append({"role": "assistant", "content": text or None, "tool_calls": tool_calls} if tool_calls else {"role": "assistant", "content": text})
        elif function_responses:
            for function_response in function_responses:
                name = function_response["name"]
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_ids.get(name, f"call_{name}"),
                    "content": json.dumps(function_response.get("response", {})),
                })
            if text:
                messages.append({"role": "user", "content": text})
        else:
            messages.append({"role": "user", "content": text})
    return messages


def _groq_tools(payload: dict) -> list[dict]:
    declarations = []
    for tool in payload.get("tools", []):
        declarations.extend(tool.get("functionDeclarations", []))
    return [{"type": "function", "function": declaration} for declaration in declarations]


def _groq_call(payload: dict) -> dict:
    from groq import Groq

    groq_payload = {
        "model": os.environ.get("GROQ_MODEL", GROQ_MODEL_DEFAULT),
        "messages": _groq_messages(payload),
        "temperature": payload.get("generationConfig", {}).get("temperature", 0.0),
        "max_completion_tokens": payload.get("generationConfig", {}).get("maxOutputTokens", 1024 if demo_cache_enabled() else 2048),
        "reasoning_effort": "low" if demo_cache_enabled() else "medium",
    }
    tools = _groq_tools(payload)
    if tools:
        groq_payload["tools"] = tools
        groq_payload["tool_choice"] = "auto"
    client = Groq(timeout=_llm_timeout_seconds(), max_retries=0)
    try:
        message = client.chat.completions.create(**groq_payload).choices[0].message
    except Exception:
        if not tools:
            raise
        # A failed Gemini tool turn may leave a history that Groq's tool parser
        # cannot replay. The history still contains the fetched evidence, so
        # let Groq finish from that evidence without issuing another tool call.
        groq_payload.pop("tools")
        groq_payload.pop("tool_choice")
        message = client.chat.completions.create(**groq_payload).choices[0].message
    parts = []
    if message.content:
        parts.append({"text": message.content})
    for tool_call in message.tool_calls or []:
        function = tool_call.function
        parts.append({"functionCall": {"name": function.name, "args": json.loads(function.arguments)}})
    return {"candidates": [{"content": {"role": "model", "parts": parts}}]}


def call(path: str, payload: dict | None = None) -> dict:
    """Use Groq, Gemini, then OpenAI with retry/failover and no model cache."""
    if payload is None or not path.endswith(":generateContent"):
        raise ValueError("AI adapter only supports generateContent requests with a payload")
    gemini_model = os.environ.get("GEMINI_AGENT_MODEL", os.environ.get("GEMINI_TEXT_MODEL", GEMINI_MODEL_DEFAULT))
    result = resilient_call(
        service="llm", operation="generate-content", fingerprint={"path": path, "payload": payload},
        providers=(("groq", lambda: _groq_call(payload)), ("gemini", lambda: _gemini_call(f"models/{gemini_model}:generateContent", payload)),
                   ("openai", lambda: {"candidates": [{"content": {"role": "model", "parts": [{"text": _openai_response("\n".join(part.get("text", "") for content in payload.get("contents", []) for part in content.get("parts", []) if "text" in part))}]}}]})),
        validate=lambda value: value if isinstance(value, dict) and value.get("candidates") else (_ for _ in ()).throw(RuntimeError("LLM returned no candidates")),
        fallback_on_terminal=True, on_notice=log, cache=False,
        attempts=1 if demo_cache_enabled() else DEFAULT_ATTEMPTS,
    )
    return result.value


def fetch_url(url: str, limit: int = 20000) -> str:
    """Fetch a URL and return a bounded, plain-text representation."""
    def fetch() -> str:
        request = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (compatible; vaxim-gemini/1.0)",
                "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
            },
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            content_type = response.headers.get("Content-Type", "")
            body = response.read(limit * 4).decode(response.headers.get_content_charset() or "utf-8", errors="replace")
        if "html" in content_type:
            body = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\\1>", " ", body)
            body = re.sub(r"(?s)<[^>]+>", " ", body)
            body = re.sub(r"[ \\t]+", " ", html.unescape(body))
            body = re.sub(r"\\n\\s*\\n+", "\\n", body)
        return body.strip()[:limit]
    return resilient_call(service="web", operation="fetch-url", fingerprint={"url": url, "limit": limit}, providers=(("origin", fetch),), on_notice=log, cache=False).value


def _post_json(url: str, payload: dict, headers: dict[str, str]) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        method="POST",
        headers={"Content-Type": "application/json", **headers},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _search_tavily(query: str, count: int) -> list[tuple[str, str, str]]:
    response = _post_json(
        "https://api.tavily.com/search",
        {"query": query, "max_results": count, "search_depth": "basic"},
        {"Authorization": f"Bearer {os.environ['TAVILY_API_KEY']}"},
    )
    return [(item.get("title", ""), item.get("url", ""), item.get("content", "")) for item in response.get("results", [])]


def _search_brave(query: str, count: int) -> list[tuple[str, str, str]]:
    url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode({"q": query, "count": count})
    request = urllib.request.Request(url, headers={"Accept": "application/json", "X-Subscription-Token": os.environ["BRAVE_API_KEY"]})
    with urllib.request.urlopen(request, timeout=30) as response:
        results = json.load(response).get("web", {}).get("results", [])
    return [(item.get("title", ""), item.get("url", ""), item.get("description", "")) for item in results[:count]]


def _search_serper(query: str, count: int) -> list[tuple[str, str, str]]:
    response = _post_json("https://google.serper.dev/search", {"q": query, "num": count}, {"X-API-KEY": os.environ["SERPER_API_KEY"]})
    return [(item.get("title", ""), item.get("link", ""), item.get("snippet", "")) for item in response.get("organic", [])[:count]]


def _search_ddg(query: str, count: int) -> list[tuple[str, str, str]]:
    from ddgs import DDGS

    with DDGS() as search:
        return [(item.get("title", ""), item.get("href", ""), item.get("body", "")) for item in search.text(query, max_results=count)]


SEARCH_BACKENDS = [
    ("tavily", "TAVILY_API_KEY", _search_tavily),
    ("brave", "BRAVE_API_KEY", _search_brave),
    ("serper", "SERPER_API_KEY", _search_serper),
    ("ddg", None, _search_ddg),
]


def web_search(query: str, n: int = 5, backend: str | None = None) -> tuple[str, list[tuple[str, str, str]]]:
    """Search configured equivalent providers without caching search results."""
    providers = []
    for name, environment_key, search in SEARCH_BACKENDS:
        if backend and name != backend:
            continue
        if environment_key and not os.environ.get(environment_key):
            continue
        providers.append((name, lambda search=search: [list(item) for item in search(query, n)]))
    if not providers:
        raise RuntimeError(f"No usable search backend configured for {backend!r}")
    result = resilient_call(
        service="search", operation="web-search", fingerprint={"query": query, "n": n, "backend": backend},
        providers=providers, validate=lambda value: value if isinstance(value, list) else (_ for _ in ()).throw(RuntimeError("Search returned an invalid payload")),
        fallback_on_terminal=True, on_notice=log, cache=False,
    )
    return result.source, [tuple(item) for item in result.value]


class GeminiLLM:
    """Compatibility-named LLM adapter: Groq, then Gemini, then OpenAI."""

    def __init__(
        self,
        model: str = GROQ_MODEL_DEFAULT,
        *,
        fallback_callback: Callable[[str], None] | None = None,
    ) -> None:
        load_dotenv()
        self.model = model
        self.gemini_model = os.environ.get("GEMINI_TEXT_MODEL", GEMINI_MODEL_DEFAULT)
        self.openai_model = os.environ.get("OPENAI_MODEL", OPENAI_MODEL_DEFAULT)
        self.fallback_callback = fallback_callback
        self._client = None
        try:
            from google import genai
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                # The shared failover layer owns retries. SDK retries multiply
                # the bounded outer attempts and can strand chat for minutes.
                self._client = genai.Client(http_options={
                    "timeout": int(_llm_timeout_seconds() * 1000), "retry_options": {"attempts": 1},
                })
        except Exception as exc:
            log(f"Gemini fallback unavailable ({type(exc).__name__})")

    def _fallback(self, source: str) -> None:
        if self.fallback_callback is not None:
            self.fallback_callback(f"Using {source} because an earlier AI provider failed")

    def _text_call(self, prompt: str, schema: type[Schema] | None = None) -> CachedCallResult:
        token = _CHAT_DEADLINE.set(time.monotonic() + 24 if demo_cache_enabled() else None)
        try:
            return self._bounded_text_call(prompt, schema)
        finally:
            _CHAT_DEADLINE.reset(token)

    def _bounded_text_call(self, prompt: str, schema: type[Schema] | None = None) -> CachedCallResult:
        schema_payload = schema.model_json_schema() if schema is not None else None
        def validate_output(value: str) -> str:
            if not isinstance(value, str) or not value.strip():
                raise RuntimeError("LLM returned an empty response")
            if schema is not None:
                schema.model_validate_json(value)
            return value
        result = resilient_call(
            service="llm", operation="structured" if schema is not None else "text",
            fingerprint={"prompt": prompt, "schema": schema_payload, "groq_model": self.model, "gemini_model": self.gemini_model, "openai_model": getattr(self, "openai_model", OPENAI_MODEL_DEFAULT)},
            providers=(("groq", lambda: self._quota_aware_groq_text(prompt, schema)), ("gemini", lambda: self._gemini_text(prompt, schema)),
                       ("openai", lambda: self._openai_text(prompt, schema))),
            validate=validate_output,
            fallback_on_terminal=True, cache=False,
            attempts=1 if demo_cache_enabled() else DEFAULT_ATTEMPTS,
        )
        if result.source in {"gemini", "openai"} and not result.cached:
            self._fallback(result.source.title())
        return result

    def _quota_aware_groq_text(self, prompt: str, schema: type[Schema] | None = None) -> str:
        while True:
            try:
                return self._groq_text(prompt, schema)
            except Exception as exc:
                kind, retry_after = classify_failure(exc)
                deadline = _CHAT_DEADLINE.get()
                # Quota estimates can move slightly between attempts. Honor
                # each reset while retaining the same absolute call deadline.
                if (demo_cache_enabled() and kind is FailureKind.CAPACITY and retry_after is not None
                        and deadline is not None and retry_after + 1 < deadline - time.monotonic()):
                    time.sleep(max(retry_after, 0.1))
                    continue
                raise

    def _gemini_text(self, prompt: str, schema: type[Schema] | None = None) -> str:
        if self._client is None:
            raise RuntimeError("Gemini fallback is unavailable")
        config = {"http_options": {"timeout": int(_llm_timeout_seconds() * 1000)}}
        if schema is not None:
            config.update({
                "response_mime_type": "application/json",
                "response_json_schema": schema.model_json_schema(),
            })
        with _QuietGoogleAfcWarning():
            response = self._client.models.generate_content(model=self.gemini_model, contents=prompt, config=config)
        if not response.text:
            raise RuntimeError("Gemini fallback returned an empty response")
        return response.text

    def _groq_text(self, prompt: str, schema: type[Schema] | None = None) -> str:
        if schema is not None:
            schema_payload = schema.model_json_schema()
            if demo_cache_enabled():
                def compact(value, field=None):
                    if isinstance(value, dict):
                        return {key: compact(item, key) for key, item in value.items()
                                if key != "title" and (key != "description" or field == "geography_scope")}
                    if isinstance(value, list):
                        return [compact(item, field) for item in value]
                    return value
                schema_payload = compact(schema_payload)
            prompt = (
                f"Return only valid JSON matching this JSON Schema:\n"
                f"{json.dumps(schema_payload)}\n\n{prompt}"
            )
        response = _groq_call({
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0 if schema is not None else 0.4,
                                 "maxOutputTokens": (1024 if schema is not None else 768) if demo_cache_enabled() else 2048},
        })
        parts = response.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise RuntimeError("Groq returned an empty response")
        return text

    def _openai_text(self, prompt: str, schema: type[Schema] | None = None) -> str:
        return _openai_response(prompt, schema)

    def structured(self, prompt: str, schema: type[Schema]) -> Schema:
        return schema.model_validate_json(self._text_call(prompt, schema).value)

    def text(self, prompt: str) -> str:
        return self._text_call(prompt).value


def json_for_prompt(value: object) -> str:
    """Serialize pydantic models and paths safely for a model prompt."""

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, indent=2, default=str)
