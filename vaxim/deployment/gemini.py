"""Gemini adapters and lightweight REST helpers used by deployment tools."""

from __future__ import annotations

import json
import html
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Protocol, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel


class StructuredLLM(Protocol):
    def structured(self, prompt: str, schema: type[BaseModel]) -> BaseModel: ...

    def text(self, prompt: str) -> str: ...


Schema = TypeVar("Schema", bound=BaseModel)
API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
GROQ_API_ROOT = "https://api.groq.com/openai/v1"
GROQ_MODEL_DEFAULT = "openai/gpt-oss-120b"
LLM_TIMEOUT_SECONDS = float(os.environ.get("VAXIM_LLM_TIMEOUT_SECONDS", "15"))


def log(*values: object) -> None:
    """Write diagnostics to stderr so model output remains pipeable."""
    print(*values, file=sys.stderr)


class _QuietGoogleAfcWarning:
    """Hide SDK advisory logs; provider failures are handled by fallback."""

    def __enter__(self):
        self.logger = logging.getLogger("google_genai.models")
        self.level = self.logger.level
        self.logger.setLevel(logging.ERROR)

    def __exit__(self, *_exc: object) -> None:
        self.logger.setLevel(self.level)


def api_key() -> str:
    """Return a configured provider key or fail with setup guidance."""
    key = (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or os.environ.get("GROQ_API_KEY")
    )
    if not key or key == "PASTE_YOUR_KEY_HERE":
        raise RuntimeError(
            "No Gemini or Groq API key configured. Set GEMINI_API_KEY or "
            "GROQ_API_KEY before using the deployment adapter."
        )
    return key


def _gemini_call(path: str, payload: dict | None = None) -> dict:
    """Call the Gemini REST API, using GET when no payload is supplied."""
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not gemini_key or gemini_key == "PASTE_YOUR_KEY_HERE":
        raise RuntimeError("No Gemini API key configured")
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        f"{API_ROOT}/{path}",
        data=data,
        method="POST" if data else "GET",
        headers={"Content-Type": "application/json", "x-goog-api-key": gemini_key},
    )
    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"Gemini API returned HTTP {exc.code}: {body}") from exc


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
        "max_completion_tokens": 2048,
        "reasoning_effort": "medium",
    }
    tools = _groq_tools(payload)
    if tools:
        groq_payload["tools"] = tools
        groq_payload["tool_choice"] = "auto"
    client = Groq(timeout=LLM_TIMEOUT_SECONDS, max_retries=0)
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
    """Call Gemini and fall back to Groq for generation requests on any error."""
    try:
        return _gemini_call(path, payload)
    except Exception as exc:
        if payload is None or not path.endswith(":generateContent"):
            raise
        log(f"Gemini failed ({type(exc).__name__}); falling back to Groq")
        try:
            return _groq_call(payload)
        except Exception as fallback_exc:
            raise RuntimeError(
                f"Gemini failed: {exc}; Groq fallback failed: {fallback_exc}. "
                "Check GEMINI_API_KEY/GROQ_API_KEY and provider model access."
            ) from fallback_exc


def fetch_url(url: str, limit: int = 20000) -> str:
    """Fetch a URL and return a bounded, plain-text representation."""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (compatible; vaxim-gemini/1.0)",
            "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        content_type = response.headers.get("Content-Type", "")
        body = response.read(limit * 4).decode(
            response.headers.get_content_charset() or "utf-8", errors="replace"
        )
    if "html" in content_type:
        body = re.sub(r"(?is)<(script|style|nav|footer|header)[^>]*>.*?</\\1>", " ", body)
        body = re.sub(r"(?s)<[^>]+>", " ", body)
        body = re.sub(r"[ \\t]+", " ", html.unescape(body))
        body = re.sub(r"\\n\\s*\\n+", "\\n", body)
    return body.strip()[:limit]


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
    """Search the first configured backend and return title, URL, snippet tuples."""
    for name, environment_key, search in SEARCH_BACKENDS:
        if backend and name != backend:
            continue
        if environment_key and not os.environ.get(environment_key):
            continue
        log(f"search:   [{name}] {query!r}")
        return name, search(query, n)
    raise RuntimeError(f"No usable search backend configured for {backend!r}")


class GeminiLLM:
    """Gemini adapter with automatic Groq/gpt fallback."""

    def __init__(
        self,
        model: str = "gemini-3.6-flash",
        *,
        fallback_callback: Callable[[str], None] | None = None,
    ) -> None:
        load_dotenv()
        self.model = model
        self.fallback_callback = fallback_callback
        self._client = None
        self._preferred_provider: str | None = None
        self._provider_timing_complete = False
        try:
            from google import genai
            if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
                self._client = genai.Client(http_options={"timeout": int(LLM_TIMEOUT_SECONDS * 1000)})
        except Exception as exc:  # Fallback is selected on the first request.
            log(f"Gemini client unavailable ({type(exc).__name__}); Groq fallback enabled")

    def _fallback(self) -> None:
        if self.fallback_callback is not None:
            self.fallback_callback("Using backup AI model")

    def _gemini_text(self, prompt: str, schema: type[Schema] | None = None) -> str:
        if self._client is None:
            raise RuntimeError("Gemini client is unavailable")
        config = None
        if schema is not None:
            config = {
                "response_mime_type": "application/json",
                "response_json_schema": schema.model_json_schema(),
            }
        with _QuietGoogleAfcWarning():
            response = self._client.models.generate_content(model=self.model, contents=prompt, config=config)
        if not response.text:
            raise RuntimeError("Gemini returned an empty response")
        return response.text

    def _select_fastest_provider(self) -> str:
        """Benchmark configured providers once, concurrently, using a harmless probe."""

        if self._provider_timing_complete:
            return self._preferred_provider or "groq"
        self._provider_timing_complete = True
        gemini_ready = self._client is not None and bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
        groq_ready = bool(os.environ.get("GROQ_API_KEY"))
        if not gemini_ready:
            self._preferred_provider = "groq"
            return self._preferred_provider
        if not groq_ready:
            self._preferred_provider = "gemini"
            return self._preferred_provider

        def timed(name: str, request: Callable[[], str]) -> tuple[str, float]:
            started = time.perf_counter()
            request()
            return name, time.perf_counter() - started

        timings: dict[str, float] = {}
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(timed, "gemini", lambda: self._gemini_text("Reply exactly: OK")),
                pool.submit(timed, "groq", lambda: self._groq_text("Reply exactly: OK")),
            ]
            for future in as_completed(futures):
                try:
                    name, elapsed = future.result()
                    timings[name] = elapsed
                except Exception as exc:
                    log(f"{type(exc).__name__} while timing an AI provider")
        if not timings:
            raise RuntimeError("Neither Gemini nor Groq completed the AI timing probe")
        self._preferred_provider = min(timings, key=timings.get)
        if len(timings) == 2:
            other = "groq" if self._preferred_provider == "gemini" else "gemini"
            ratio = timings[other] / timings[self._preferred_provider]
            message = (
                f"Using faster AI model: {self._preferred_provider.title()} "
                f"({timings[self._preferred_provider]:.2f}s vs {other.title()} {timings[other]:.2f}s; {ratio:.1f}x faster)"
            )
            log(message)
            if self.fallback_callback is not None:
                self.fallback_callback(message)
        return self._preferred_provider

    def _groq_text(self, prompt: str, schema: type[Schema] | None = None) -> str:
        if schema is not None:
            prompt = (
                f"Return only valid JSON matching this JSON Schema:\n"
                f"{json.dumps(schema.model_json_schema())}\n\n{prompt}"
            )
        response = _groq_call({
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0},
        })
        parts = response.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        text = "".join(part.get("text", "") for part in parts).strip()
        if not text:
            raise RuntimeError("Groq returned an empty response")
        return text

    def structured(self, prompt: str, schema: type[Schema]) -> Schema:
        provider = self._select_fastest_provider()
        try:
            text = self._gemini_text(prompt, schema) if provider == "gemini" else self._groq_text(prompt, schema)
            return schema.model_validate_json(text)
        except Exception as exc:
            fallback = "groq" if provider == "gemini" else "gemini"
            log(f"{provider.title()} structured request failed ({type(exc).__name__}); trying {fallback.title()}")
            self._fallback()
            text = self._groq_text(prompt, schema) if fallback == "groq" else self._gemini_text(prompt, schema)
            return schema.model_validate_json(text)

    def text(self, prompt: str) -> str:
        provider = self._select_fastest_provider()
        try:
            return self._gemini_text(prompt) if provider == "gemini" else self._groq_text(prompt)
        except Exception as exc:
            fallback = "groq" if provider == "gemini" else "gemini"
            log(f"{provider.title()} text request failed ({type(exc).__name__}); trying {fallback.title()}")
            self._fallback()
            return self._groq_text(prompt) if fallback == "groq" else self._gemini_text(prompt)


def json_for_prompt(value: object) -> str:
    """Serialize pydantic models and paths safely for a model prompt."""

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, indent=2, default=str)
