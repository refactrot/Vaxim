"""Check real AI interpretation of pending geography answers; never cache replies."""
from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path

from scripts.benchmark_riverside_demo import TimedLLM
from vaxim.deployment.agents import MasterAgent
from vaxim.deployment.scenario import Scenario, AutonomousRun, AutonomousStep


CASES = [
    ("city", "city"), ("city", "city"), ("city", "city"),
    ("county", "county"), ("the urban one", "city"),
    ("not the county, the city", "city"),
    ("the county rather than just the city", "county"),
    ("What's the difference between them?", None),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/ai_geography_clarification.json"))
    args = parser.parse_args()
    llm = TimedLLM()
    master = MasterAgent(llm=llm)
    results = []
    started = time.perf_counter()
    for message, expected in CASES:
        scenario = Scenario()
        scenario.update_request(city="Riverside", state="CA")
        question = "Do you want the vaccination plan for the city of Riverside, CA or for Riverside County, CA?"
        scenario.append_history("user", "create a vax plan for riverside california")
        scenario.append_history("master", question)
        scenario.autonomous_runs["pending"] = AutonomousRun(
            prompt="create a vax plan for riverside california", status="blocked", next_step=question,
            steps=[AutonomousStep(specialist="validation", status="blocked", check="The study geography is ambiguous."),
                   AutonomousStep(specialist="data", actions=["prepare_population"])],
        )
        before = len(llm.calls)
        intent = master.record_user_facts(message, scenario)
        calls = llm.calls[before:]
        passed = bool(intent.model_parsed and intent.geography_scope == expected
                      and scenario.request.geography_scope == expected and len(calls) == 1
                      and calls[0].get("cached") is False
                      and calls[0].get("schema") == "ClarificationTurnIntent"
                      and (expected is None or intent.resume_pending and intent.turn_kind == "work"))
        results.append({"message": message, "expected": expected, "scope": intent.geography_scope,
                        "model_parsed": intent.model_parsed, "passed": passed, "calls": calls})
        print("PASS" if passed else "FAIL", repr(message), flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"passed": all(item["passed"] for item in results),
                                          "seconds": round(time.perf_counter() - started, 3), "results": results}, indent=2), encoding="utf-8")
    raise SystemExit(0 if all(item["passed"] for item in results) else 1)


if __name__ == "__main__":
    main()
