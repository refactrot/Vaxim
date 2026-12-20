"""Opt-in live intent evaluation. Offline fallback is a failure, not AI evidence.

Run: python -m scripts.evaluate_conversation --live --output output/conversation_eval.json
This checks real model interpretation without launching data/optimizer jobs.
Browser end-to-end verification is a separate check.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from vaxim.deployment.agent_intent import _authorized_actions
from vaxim.deployment.agents import MasterAgent
from vaxim.deployment.gemini import GeminiLLM
from vaxim.deployment.scenario import AutonomousRun, AutonomousStep, PlacementCandidate, Scenario


class TracedLLM(GeminiLLM):
    def __init__(self):
        super().__init__()
        self.calls = []

    def _text_call(self, prompt, schema=None):
        try:
            result = super()._text_call(prompt, schema)
        except Exception as exc:
            self.calls.append({"operation": "structured" if schema else "text", "error": str(exc)})
            raise
        self.calls.append({"operation": "structured" if schema else "text", "provider": result.source,
                           "cached": result.cached})
        return result


CASES = [
    ("what can you do?", "conversation", None),
    ("How could you help a county vaccination team?", "conversation", None),
    ("hello", "conversation", None),
    ("Great, thanks.", "conversation", None),
    ("What is a synthetic population?", "conversation", None),
    ("Explain routing in ordinary language.", "conversation", None),
    ("Do not run optimization. Explain the triangle.", "conversation", None),
    ("If I had two vans, what would simulation tell me?", "conversation", None),
    ("What is the difference between coverage and underserved access?", "conversation", None),
    ("Can you guarantee these are actual attendance forecasts?", "conversation", None),
    ("Write a song about the moon", "conversation", None),
    ("What information do you need before making a plan?", "conversation", None),
    ("can you create a vax plan for hinds, ms?", "plan", None),
    ("Help me build mobile vaccination options for Cook County, Illinois.", "plan", None),
    ("Let's make a vaccination deployment plan for King County, WA", "plan", None),
    ("actually, can you do riverside, california?", "plan", "planning"),
    ("city", "city", "geography"),
    ("the county please", "county", "geography"),
    ("Great, thanks. I want to see 1-6 locations, use existing healthcare as depots, and make it 30 days. Prioritizing coverage.", "inputs", "planning"),
    ("Coverage matters most", "coverage", "planning"),
    ("Could we look at between one and six locations and keep the current healthcare depots? Focus on access for underserved residents.", "equity", "planning"),
    ("I want triangle 5. My budget is 2 vans, route them and run a simulation to rank the popularity of each site and demographic/access patterns.", "route_simulate", "routing"),
    ("Use the fifth triangle option, send my two vans, then simulate attendance and compare sites", "route_simulate", "routing"),
    ("Do not route it yet; explain why triangle 5 is different from triangle 1.", "conversation", "routing"),
    ("How is infection impacted with and without the plan? Run both and compare aggregate SEIRD counts.", "infection", "routing"),
    ("Restart the with-plan versus no-plan infection simulations and summarize the differences.", "infection", "routing"),
    ("What does SEIRD mean? Don't run anything.", "conversation", "routing"),
]


def scenario_for(context):
    scenario = Scenario()
    if context:
        scenario.update_request(city="Riverside" if context == "geography" else "Hinds County", state="CA" if context == "geography" else "MS")
        scenario.append_history("user", "Create a vaccination plan for " + scenario.request.city + ", " + scenario.request.state)
        owner = {"geography": "validation", "planning": "optimize", "routing": "route"}[context]
        question = {"geography": "Do you mean Riverside County or the city of Riverside?",
                    "planning": "What range of locations, depot policy and planning priority should I use?",
                    "routing": "The candidates are ready. Which triangle and how many vans should I route?"}[context]
        scenario.append_history("master", question)
        scenario.autonomous_runs["pending"] = AutonomousRun(prompt="Create a vaccination plan", status="blocked", next_step=question,
            steps=[AutonomousStep(specialist=owner, actions=[] if owner == "validation" else [owner], status="blocked")])
        if context == "routing":
            for number in range(1, 11):
                name = f"triangle_{number:02d}"
                scenario.candidates[name] = PlacementCandidate(id=name, source="triangle", title=f"Triangle {number}")
    return scenario


def check(expected, intent, actions):
    if not intent.model_parsed:
        return False
    if expected == "conversation":
        return intent.turn_kind == "conversation" and not actions
    if expected == "plan":
        return intent.plan_requested and bool(intent.city and intent.state)
    if expected in {"city", "county"}:
        return intent.geography_scope == expected and intent.resume_pending and intent.state == "CA"
    if expected == "inputs":
        return (intent.minimum_mobile_units, intent.mobile_units, intent.site_flexibility,
                intent.planning_horizon_days, intent.planning_emphasis) == (1, 6, "fixed_default_depots", 30, "coverage")
    if expected == "coverage":
        # The supervisor resumes a pending step from supplied planning facts.
        return intent.planning_emphasis == "coverage" and intent.turn_kind != "conversation"
    if expected == "equity":
        return intent.planning_emphasis == "mua" and intent.mobile_units == 6 and intent.site_flexibility == "fixed_default_depots"
    if expected == "infection":
        return "compare_infection" in actions and "simulate_uptake" not in actions
    # Result evidence is read by the final responder even without an inspect task.
    return {"route", "simulate_uptake"} <= actions and "compare_infection" not in actions and intent.route_candidate_id == "triangle_05" and intent.route_van_count == 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=Path("output/conversation_eval.json"))
    parser.add_argument("--delay", type=float, default=8, help="Seconds between provider calls to respect shared quotas")
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()
    llm = TracedLLM()
    master = MasterAgent(llm=llm)
    results = []
    for message, expected, context in CASES[args.start_index:]:
        scenario = scenario_for(context)
        llm.calls.clear()
        intent = master.extract_turn_intent(message, scenario)
        actions = _authorized_actions(intent, message, scenario)
        passed = check(expected, intent, actions)
        results.append({"message": message, "expected": expected, "passed": passed,
                        "live_parse": intent.model_parsed, "intent": intent.model_dump(),
                        "actions": sorted(actions), "calls": list(llm.calls)})
        print(f"{'PASS' if passed else 'FAIL'} {message}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"passed": sum(item["passed"] for item in results),
                                         "total": len(results), "results": results}, indent=2), encoding="utf-8")
        time.sleep(args.delay)
    raise SystemExit(0 if all(item["passed"] for item in results) else 1)


if __name__ == "__main__":
    main()
