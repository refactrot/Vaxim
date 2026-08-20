#!/usr/bin/env python3
"""Interactive chatbot interface for the full Vaxim deployment workflow.

The workflow itself lives in :mod:`vaxim.deployment.workflow`. This module is
intentionally thin: it loads a checkpoint, sends each user turn to the agent,
persists the resulting state, and renders the next question or final report.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vaxim.deployment.adapters import development_optimizer, development_simulator, vaxim_population_loader
from vaxim.deployment.checkpoints import WorkflowRunStore
from vaxim.deployment.gemini import GeminiLLM
from vaxim.deployment.services import DeploymentServices
from vaxim.deployment.research import GeminiGroundedResearcher
from vaxim.deployment.workflow import ToolCallingDeploymentWorkflow
from vaxim.deployment.workflow_models import WorkflowRun


def build_default_services() -> DeploymentServices:
    """Build the development service set used by the terminal chatbot."""
    load_dotenv()
    text_model = os.getenv("GEMINI_TEXT_MODEL", "gemini-3.6-flash")
    search_model = os.getenv("GEMINI_SEARCH_MODEL", "gemini-2.5-flash")
    data_dir = os.getenv("VAXIM_DATA_DIR", "data")
    return DeploymentServices(
        llm=GeminiLLM(model=text_model),
        research=GeminiGroundedResearcher(model=search_model),
        load_population=vaxim_population_loader(data_dir),
        optimizer=development_optimizer,
        simulate=development_simulator,
    )


class DeploymentChatbot:
    """Checkpointed chat façade suitable for a terminal, API, or web UI."""

    def __init__(self, workflow: ToolCallingDeploymentWorkflow, store: WorkflowRunStore) -> None:
        self.workflow = workflow
        self.store = store

    def start(self, message: str) -> tuple[WorkflowRun, str]:
        return self._run(self.workflow.new_run(), message)

    def continue_run(self, run_id: str, message: str) -> tuple[WorkflowRun, str]:
        return self._run(self.store.load(run_id), message)

    def _run(self, run: WorkflowRun, message: str) -> tuple[WorkflowRun, str]:
        updated, reply = self.workflow.run_turn(run, message)
        self.store.save(updated)
        return updated, reply


def _print_turn(run: WorkflowRun, reply: str) -> None:
    print(f"\nrun: {run.run_id}")
    print(run.final_report or reply)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vaxim's tool-calling vaccination-deployment chatbot")
    parser.add_argument("-m", "--model", default=os.getenv("VAXIM_AGENT_MODEL", "gemini-3.1-flash-lite"))
    parser.add_argument("-1", "--once", metavar="MESSAGE", help="send one message and exit")
    parser.add_argument("--resume", metavar="RUN_ID", help="continue a previously saved run")
    parser.add_argument("--runs-dir", default=os.getenv("VAXIM_RUNS_DIR", ".vaxim/runs"))
    args = parser.parse_args()

    chatbot = DeploymentChatbot(
        ToolCallingDeploymentWorkflow(build_default_services(), model=args.model),
        WorkflowRunStore(args.runs_dir),
    )

    if args.once:
        run, reply = chatbot.continue_run(args.resume, args.once) if args.resume else chatbot.start(args.once)
        _print_turn(run, reply)
        return

    run: WorkflowRun | None = None
    if args.resume:
        run = chatbot.store.load(args.resume)
        print(f"Resumed run: {run.run_id}")
        if run.pending_question:
            print(run.pending_question)
    else:
        print("Vaxim deployment planner. Describe the city, outbreak, available units, and equity priority.")
        print("Type 'exit' to quit. The run ID is printed after every turn.\n")

    while True:
        try:
            message = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if message.lower() in {"exit", "quit"}:
            return
        if not message:
            continue
        run, reply = chatbot.continue_run(run.run_id, message) if run else chatbot.start(message)
        _print_turn(run, reply)


if __name__ == "__main__":
    main()
