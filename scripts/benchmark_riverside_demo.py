"""Prepare and time the Riverside city chat using real, uncached AI calls.

python -m scripts.benchmark_riverside_demo --prepare --require-cached
Use --prepare once to index verified legacy outputs. Missing stages run normally
to populate the cache; time a second run with --require-cached afterward.
"""
from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path

from vaxim.deployment.demo_cache import _paths_exist, file_digest, simulation_cache_key
from vaxim.deployment.operations import UptakeRequest
from vaxim.deployment.scenario import Scenario, ScenarioStore
from vaxim.deployment.terminal import MasterTerminal
from vaxim.deployment.gemini import GeminiLLM
from vaxim.deployment.agents import MasterAgent


PROMPTS = [
    "what can you do?",
    "can you help me create a vax plan for riverside?",
    "riverside city.",
    "I want to see 1-6 locations, use the existing healthcare as depots, and make it 30 days and prioritize coverage.",
    "triangle 5. My budget is 2 vans, route them and run a simulation to rank the popularity of each site and demographic/access patterns.",
    "How is infection impacted with and without the plan?",
]


class TimedLLM(GeminiLLM):
    def __init__(self):
        super().__init__()
        self.calls = []

    def structured(self, prompt, schema):
        result = super().structured(prompt, schema)
        self.calls[-1].update({"schema": schema.__name__, "parsed_scope": result.geography_scope})
        print("Parsed intent:", result.model_dump(exclude_none=True, exclude_defaults=True), flush=True)
        return result

    def _text_call(self, prompt, schema=None):
        started = time.perf_counter()
        try:
            result = super()._text_call(prompt, schema)
        except Exception as exc:
            self.calls.append({"kind": "intent" if schema else "response", "seconds": round(time.perf_counter() - started, 3),
                               "error": type(exc).__name__})
            print("Live call failed:", type(exc).__name__, flush=True)
            raise
        self.calls.append({"kind": "intent" if schema else "response", "seconds": round(time.perf_counter() - started, 3),
                           "provider": result.source, "cached": result.cached})
        return result

    def _provider_call(self, name, invoke):
        try:
            return invoke()
        except Exception as exc:
            headers = getattr(exc, "headers", {}) or getattr(getattr(exc, "response", None), "headers", {}) or {}
            print("Provider diagnostic:", name, type(exc).__name__, getattr(exc, "status_code", None),
                  {key: headers.get(key) for key in ("retry-after", "x-ratelimit-remaining-tokens", "x-ratelimit-remaining-requests", "x-ratelimit-reset-tokens")
                   if headers.get(key) is not None}, flush=True)
            if name == "groq" and getattr(exc, "status_code", None) == 429:
                print("Groq quota:", getattr(exc, "body", None), flush=True)
            raise

    def _groq_text(self, prompt, schema=None):
        return self._provider_call("groq", lambda: super(TimedLLM, self)._groq_text(prompt, schema))

    def _gemini_text(self, prompt, schema=None):
        return self._provider_call("gemini", lambda: super(TimedLLM, self)._gemini_text(prompt, schema))

    def _openai_text(self, prompt, schema=None):
        return self._provider_call("openai", lambda: super(TimedLLM, self)._openai_text(prompt, schema))


def index_legacy_outputs(store: ScenarioStore) -> list[str]:
    """Adopt only completed outputs whose recorded inputs and capacities match.

    Older uptake artifacts lack input hashes. For these require a matching paired
    experiment's hashed population/model/POIs as well as the uptake output's
    original outlet capacities and seeds. Never invent missing simulation data.
    """
    indexed = []
    for path in store.directory.glob("*.json"):
        scenario = Scenario.model_validate_json(path.read_text(encoding="utf-8"))
        if (scenario.request.city, scenario.request.state, scenario.request.geography_scope) != ("Riverside", "CA", "city"):
            continue
        request_artifact = next((a for a in reversed(list(scenario.artifacts.values()))
                                 if a.kind == "abm_uptake_request" and _paths_exist(a)), None)
        if request_artifact is None:
            continue
        request = UptakeRequest.model_validate_json(Path(request_artifact.paths["json"]).read_text(encoding="utf-8"))
        infection_key = simulation_cache_key(scenario, request, "infection_comparison")
        verified = False
        for artifact in scenario.artifacts.values():
            if artifact.kind != "infection_comparison" or not _paths_exist(artifact):
                continue
            manifest = json.loads(Path(artifact.paths["manifest"]).read_text(encoding="utf-8"))
            recorded = manifest.get("inputs_sha256", {})
            if not recorded or any(not Path(name).is_file() or file_digest(name) != digest for name, digest in recorded.items()):
                continue
            if any(str(Path(name).resolve()) not in {str(Path(p).resolve()) for p in recorded}
                   for name in (request.population_csv, request.behavior_model_path)):
                continue
            if any(manifest.get(field) != infection_key[field] for field in ("days", "seeds", "outlets")):
                continue
            artifact.summary["demo_cache_key"] = infection_key
            verified = True
        if not verified:
            continue
        uptake_key = simulation_cache_key(scenario, request, "uptake_simulation")
        for artifact in scenario.artifacts.values():
            if artifact.kind != "uptake_simulation" or not _paths_exist(artifact):
                continue
            summary = json.loads(Path(artifact.paths["uptake_summary"]).read_text(encoding="utf-8"))
            if (summary.get("days") != uptake_key["days"] or summary.get("seeds") != request.seeds[:-1]
                    or summary.get("outlets") != uptake_key["outlets"]
                    or artifact.summary.get("integrated_seed") != request.seeds[-1]):
                continue
            artifact.summary["demo_cache_key"] = uptake_key
        store.save(scenario)
        indexed.append(scenario.scenario_id)
    return indexed


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--require-cached", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=300)
    parser.add_argument("--geography-answer", default="city", help="Reply to the city/county clarification")
    parser.add_argument("--output", type=Path, default=Path("output/riverside_demo_benchmark.json"))
    args = parser.parse_args()
    import os
    os.environ["VAXIM_DEMO_CACHE"] = "1"
    store = ScenarioStore(".vaxim/scenarios")
    if args.prepare:
        print("Indexed verified saved scenarios:", index_legacy_outputs(store), flush=True)
    llm = TimedLLM()
    terminal = MasterTerminal(store, master=MasterAgent(llm=llm), open_visualizations=False)
    if args.require_cached:
        def reject_compute(*_args, **_kwargs):
            raise RuntimeError("A required cache entry is missing; prepare outputs before the timed check.")
        terminal.jobs.submit = reject_compute
    report = {"turns": [], "limit_seconds": args.max_seconds, "passed": False}
    started = time.perf_counter()
    try:
        for index, prompt in enumerate(PROMPTS):
            if index == 2 and terminal.scenario.request.geography_scope == "city":
                raise RuntimeError("The unqualified Riverside request skipped the city/county clarification; the short answer was not tested.")
            if index == 2:
                prompt = args.geography_answer
            calls_before = len(llm.calls)
            turn_start = time.perf_counter()
            response = terminal.execute_autonomous(prompt, progress_note=lambda text: print(text, flush=True))
            elapsed = time.perf_counter() - turn_start
            scenario = terminal.scenario
            kinds = sorted({a.kind for a in scenario.artifacts.values()})
            status = next(reversed(scenario.autonomous_runs.values())).status if scenario.autonomous_runs else "conversation"
            report["turns"].append({"prompt": prompt, "seconds": round(elapsed, 3), "status": status, "artifacts": kinds})
            print(f"{elapsed:.2f}s {prompt}\n{response}\n", flush=True)
            if "AI planning service is temporarily unavailable" in response or "AI response service is temporarily unavailable" in response:
                raise RuntimeError("Live intent parsing failed; this is not a successful timing result.")
            if args.require_cached and scenario.jobs:
                raise RuntimeError("A compute job ran instead of reusing complete cached outputs.")
            if time.perf_counter() - started >= args.max_seconds:
                raise RuntimeError("The complete prompt sequence exceeded its time budget.")
            if index == 2:
                interpretation = [call for call in llm.calls[calls_before:] if call["kind"] == "intent"]
                if (not interpretation or interpretation[0].get("cached") is not False
                        or interpretation[0].get("parsed_scope") != "city"
                        or scenario.request.geography_scope != "city"):
                    raise RuntimeError("The short geography answer was not resolved by a live AI call.")
            if index == 3 and len(scenario.candidates) != 10:
                raise RuntimeError("The planning prompt did not produce the ten triangle options.")
            if index == 4 and (scenario.selected_candidate_id != "triangle_05" or "uptake_simulation" not in kinds):
                raise RuntimeError("The route/simulation prompt did not complete the selected plan.")
            if index == 4:
                route = next(reversed(scenario.routes.values()))
                route_summary = scenario.artifacts[route.artifact_id].summary
                if (scenario.request.mobile_units != 6 or route_summary.get("fleet") != 2
                        or route_summary.get("horizon_days") != 30):
                    raise RuntimeError("The routing budget or placement range changed unexpectedly.")
            if index == 5 and "infection_comparison" not in kinds:
                raise RuntimeError("The infection prompt did not produce its paired comparison.")
        report["passed"] = True
    finally:
        report["total_seconds"] = round(time.perf_counter() - started, 3)
        report["scenario_id"] = terminal.scenario.scenario_id if terminal.scenario else None
        report["jobs_started"] = len(terminal.scenario.jobs) if terminal.scenario else 0
        report["live_calls"] = llm.calls
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        terminal.jobs.executor.shutdown(wait=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
