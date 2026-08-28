"""Master-only terminal for user-directed Vaxim scenarios."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

# Allow ``python terminal.py`` from this directory as a convenience while
# retaining normal package imports for ``python -m vaxim.deployment.terminal``.
# Python gives a directly executed file no package context, so it otherwise
# cannot resolve Vaxim's relative imports.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from vaxim.deployment.agents import AgentResult, MasterAgent
    from vaxim.deployment.candidates import candidate_table
    from vaxim.deployment.gemini import GeminiLLM
    from vaxim.deployment.jobs import ManagedJobRunner
    from vaxim.deployment.operations import MasterOperations
    from vaxim.deployment.operations import MobilityRequest, PopulationRequest, RouteRequest, TriangleRequest, UptakeRequest
    from vaxim.deployment.scenario import Scenario, ScenarioStore
else:
    from .agents import AgentResult, MasterAgent
    from .candidates import candidate_table
    from .gemini import GeminiLLM
    from .jobs import ManagedJobRunner
    from .operations import MasterOperations
    from .operations import MobilityRequest, PopulationRequest, RouteRequest, TriangleRequest, UptakeRequest
    from .scenario import Scenario, ScenarioStore


HELP = """Commands:
  /new [city=... state=... outbreak=...]   start a scenario
  /resume <scenario-id>                    resume a saved scenario
  /status | /artifacts | /jobs | /job <id> inspect shared state
  /cancel <job-id>                           cancel active work
  /show candidates | /select <candidate-id> inspect/select a plan
  /population <request.json> | /mobility <request.json> | /triangle <request.json>
  /route <request.json> | /train-behavior <request.json>
  /simulate-uptake <request.json>          queue explicit background work
  /help | /exit

All other messages go to the master agent. The master may dispatch internal
specialists for that request, but never selects a plan or starts unrelated work.
"""


class MasterTerminal:
    def __init__(self, store: ScenarioStore, master: MasterAgent | None = None, *, use_llm: bool = True) -> None:
        # GeminiLLM itself attempts Gemini first and uses Groq on failure.  It
        # is constructed even when only GROQ_API_KEY is configured; dispatch
        # then falls back to the deterministic parser if neither provider works.
        llm = GeminiLLM() if use_llm else None
        self.store, self.master = store, master or MasterAgent(llm=llm)
        self.jobs = ManagedJobRunner(store)
        self.operations = MasterOperations(self.jobs)
        self.scenario: Scenario | None = None

    def _require_scenario(self) -> Scenario:
        if self.scenario is None:
            raise ValueError("No active scenario. Use /new or /resume <scenario-id>.")
        return self.scenario

    def execute(self, message: str) -> str:
        message = message.strip()
        if not message:
            return ""
        if message.startswith("/"):
            return self._command(message)
        if self.scenario is None:
            # A user may begin with a real question.  The master records only
            # facts contained in it, then the normal specialist dispatch rules
            # apply; it never asks the user to run an intake command first.
            self.scenario = Scenario()
        scenario = self._require_scenario()
        active = self._active_job(scenario)
        if active is not None:
            return self._job_update(active)
        results = self.master.dispatch(message, scenario)
        selected_triangle = self._routing_triangle_selection(message, scenario)
        if selected_triangle is not None:
            try:
                scenario.select_candidate(selected_triangle)
                requested_vans = self._requested_route_van_count(message)
                if requested_vans is None:
                    self.operations.queue_default_route(scenario)
                else:
                    self.operations.queue_default_route(scenario, van_count=requested_vans)
            except Exception as exc:
                results.append(AgentResult(summary="The routing plan was not queued.", blockers=[str(exc)]))
            else:
                response = (
                    f"Selected {selected_triangle} and started its routing plan with "
                    f"{requested_vans if requested_vans is not None else 'the profile-default'} vans and the default healthcare depots. "
                    "Vaxim will calculate road routes, create the schedule, and open the interactive route map when it finishes."
                )
                scenario.append_history("master", response)
                self.store.save(scenario)
                return response
        van_count = self.master.record_mobile_van_count(message, scenario)
        planning_request = self._planning_request_for(message, scenario)
        if van_count is not None and planning_request is None and any(artifact.kind == "synthetic_population" for artifact in scenario.artifacts.values()):
            response = self.master.plan_setup_followup(scenario, van_count)
            self.store.save(scenario)
            return response
        triangle_request = planning_request or self._triangle_request_for(message, scenario)
        if triangle_request is not None:
            try:
                has_mobility = any(
                    artifact.kind == "weekly_mobility" and artifact.paths.get("legs") and artifact.paths.get("poi_csv")
                    for artifact in scenario.artifacts.values()
                )
                if has_mobility:
                    if not triangle_request.trip_legs_csv:
                        mobility = next(
                            artifact for artifact in scenario.artifacts.values()
                            if artifact.kind == "weekly_mobility" and artifact.paths.get("legs") and artifact.paths.get("poi_csv")
                        )
                        triangle_request = triangle_request.model_copy(update={
                            "trip_legs_csv": mobility.paths["legs"], "poi_csv": mobility.paths["poi_csv"],
                        })
                    self.operations.queue_triangle(scenario, triangle_request)
                else:
                    self.operations.queue_mobility_and_triangle(scenario, triangle_request, population_limit=10_000)
            except Exception as exc:
                results.append(AgentResult(summary="The optimizer was not queued.", blockers=[str(exc)]))
            else:
                response = "Running the placement optimizer now. "
                if has_mobility:
                    response += "It will evaluate the 10 Pareto triangle profiles and open the plan-triangle map when it finishes."
                else:
                    response += (
                        "It will first generate seven-day trip chains for a representative 10,000-agent sample, "
                        "then evaluate the 10 Pareto triangle profiles and open the plan-triangle map."
                    )
                scenario.append_history("master", response)
                self.store.save(scenario)
                return response
        data_preparation_started = False
        # A completed or failed population job is historical state, not a
        # lock.  A new, explicit request from the user is a new run.  The
        # active-job check above remains the concurrency guard.
        if self._population_build_requested(message, scenario) or self._has_new_valid_location(results, scenario):
            try:
                job = self.operations.queue_data_preparation(
                    scenario, county=scenario.request.city or "", state=scenario.request.state or ""
                )
                results.append(AgentResult(
                    summary=f"Building the synthetic population for {scenario.request.city}, {scenario.request.state}: downloading inputs, generating agents, then opening the map.",
                    job_ids=[job.id],
                ))
                data_preparation_started = True
            except Exception as exc:
                results.append(AgentResult(summary="The population job was not queued.", blockers=[str(exc)]))
        if data_preparation_started:
            response = (
                f"Hang tight - I'm downloading the population-generation inputs for "
                f"{scenario.request.city}, {scenario.request.state} into data/web, then generating the synthetic population and opening its map. "
                "I'll return the prompt when the full process finishes; press Ctrl+C to cancel."
            )
            scenario.append_history("master", response)
        else:
            response = self.master.respond(message, scenario, results)
        self.store.save(scenario)
        return response

    @staticmethod
    def _routing_triangle_selection(message: str, scenario: Scenario) -> str | None:
        """Accept a named triangle point (or confirmation) as authorization to route it."""
        match = re.search(r"\btriangle[\s_-]*(\d{1,2})\b", message, re.I)
        if match is not None:
            candidate_id = f"triangle_{int(match.group(1)):02d}"
            selected = bool(re.search(r"\b(?:like|choose|select|use|want|route|routing|schedule)\b", message, re.I))
            return candidate_id if selected and candidate_id in scenario.candidates else None
        # A follow-up such as "yes, use the default data" should continue the
        # already selected triangle, rather than reopening data preparation.
        confirms_default = bool(re.search(r"\b(?:yes|confirm|proceed|go ahead)\b", message, re.I)) and bool(
            re.search(r"\b(?:default|prepared|population|mobility|data)\b", message, re.I)
        )
        if confirms_default and scenario.selected_candidate_id in scenario.candidates:
            return scenario.selected_candidate_id
        return None

    @staticmethod
    def _requested_route_van_count(message: str) -> int | None:
        """Extract an explicit fleet override for a routing request only."""
        if not re.search(r"\b(?:route|routing|schedule|vans?)\b", message, re.I):
            return None
        match = re.search(r"\b(?:using|with|for)\s+(\d{1,2})\s*(?:mobile\s+)?vans?\b", message, re.I)
        if match is None:
            return None
        count = int(match.group(1))
        return count if count >= 1 else None

    @staticmethod
    def _planning_request_for(message: str, scenario: Scenario) -> TriangleRequest | None:
        """Turn the three post-population planning answers into a runnable request.

        This is intentionally deterministic: the user-provided fleet range and
        priority become optimizer inputs rather than conversational context.
        """
        if not scenario.request.city or not scenario.request.state:
            return None
        population = next((artifact.paths.get("csv") for artifact in scenario.artifacts.values()
                           if artifact.kind == "synthetic_population" and artifact.paths.get("csv")), None)
        if not population or not Path(population).is_file():
            return None
        text = message.casefold()
        range_match = re.search(r"\b(?:compare\s*)?(\d{1,2})\s*(?:-|–|to|through)\s*(\d{1,2})\b", text)
        single_match = re.search(r"\b(\d{1,2})\s*(?:mobile\s+)?(?:locations?|vans?)\b", text)
        if range_match:
            k_min, k_max = map(int, range_match.groups())
        elif single_match:
            k_min = k_max = int(single_match.group(1))
        else:
            return None
        if k_min < 1 or k_max < k_min:
            return None
        fixed_depots = bool(re.search(r"\b(?:keep|fixed|default)\b.{0,40}\bdepots?\b|\bdepots?\b.{0,40}\b(?:fixed|default)\b", text))
        all_eligible = bool(re.search(r"\ball eligible|all locations|flexible sites?\b", text))
        if fixed_depots:
            flexibility = "fixed_default_depots"
        elif all_eligible:
            flexibility = "all_eligible"
        else:
            return None
        if re.search(r"\b(?:mua(?:[-/ ]?p)?|underserved|desert)\b", text):
            emphasis, recommended = "mua", "triangle_07"
        elif re.search(r"\b(?:fewer resources|resources?|smallest fleet)\b", text):
            emphasis, recommended = "resources", "triangle_10"
        elif re.search(r"\b(?:broad coverage|coverage)\b", text):
            emphasis, recommended = "coverage", "triangle_01"
        else:
            return None
        scenario.request = scenario.request.model_validate({
            **scenario.request.model_dump(), "minimum_mobile_units": k_min, "mobile_units": k_max,
            "site_flexibility": flexibility, "planning_emphasis": emphasis,
        })
        scenario.touch()
        output_dir = Path(population).parent / "deployment" / "split_triangle"
        return TriangleRequest(
            county=scenario.request.city, state=scenario.request.state, trip_legs_csv="", poi_csv="",
            population_csv=population, output_dir=str(output_dir), k_min=k_min, k_max=k_max,
            recommended_profile_id=recommended, depot_policy=flexibility,
        )

    @staticmethod
    def _triangle_request_for(message: str, scenario: Scenario) -> TriangleRequest | None:
        """Build the default triangle run from Vaxim's prepared artifacts.

        A plain-language request to optimize is enough once the population and
        weekly mobility inputs exist. The triangle already exposes all policy
        trade-offs, so it is unnecessary to ask the user to select one before
        running it.
        """

        if not re.search(r"\b(optimi[sz]\w*|run (?:the )?optimizer|placement plan|plan triangle)\b", message, re.I):
            return None
        if not scenario.request.city or not scenario.request.state:
            return None
        population = next((artifact.paths.get("csv") for artifact in scenario.artifacts.values()
                           if artifact.kind == "synthetic_population" and artifact.paths.get("csv")), None)
        mobility = next((artifact for artifact in scenario.artifacts.values()
                         if artifact.kind == "weekly_mobility" and artifact.paths.get("legs") and artifact.paths.get("poi_csv")), None)
        if not population or mobility is None:
            return None
        legs, poi_csv = mobility.paths["legs"], mobility.paths["poi_csv"]
        if not (Path(population).is_file() and Path(legs).is_file() and Path(poi_csv).is_file()):
            return None
        return TriangleRequest(
            county=scenario.request.city, state=scenario.request.state,
            trip_legs_csv=legs, poi_csv=poi_csv, population_csv=population,
            output_dir=str(Path(legs).parent / "split_triangle"),
        )

    @staticmethod
    def _population_build_requested(message: str, scenario: Scenario) -> bool:
        """Return whether this message explicitly asks to build the population.

        Location validation is required before work is queued.  This makes
        ``regenerate the synthetic population`` work after a failed or
        completed run without allowing a casual follow-up message to restart
        an expensive job.
        """

        location_valid = any(
            artifact.kind == "study_validation"
            and artifact.summary.get("location", {}).get("valid") is True
            for artifact in scenario.artifacts.values()
        )
        if not location_valid:
            return False

        request = message.casefold()
        asks_for_population = bool(re.search(
            r"\b(?:synthetic\s+population|synthetic\s+pop|synth(?:etic)?\s*pop|population)\b",
            request,
        ))
        asks_to_run = bool(re.search(
            r"\b(?:get|generate|build|create|make|produce|regenerate|rebuild|rerun|run)\b",
            request,
        ))
        if asks_for_population and asks_to_run:
            return True

        # After an earlier population run, concise retry language has an
        # unambiguous target in this scenario.
        has_previous_population_job = any(
            job.kind == "build_synthetic_population" for job in scenario.jobs.values()
        )
        return has_previous_population_job and bool(re.search(r"\b(?:regenerate|rebuild|rerun)\b", request))

    @staticmethod
    def _has_new_valid_location(results: list[AgentResult], scenario: Scenario) -> bool:
        """Start data preparation exactly once after a fresh valid location check."""

        for result in results:
            for artifact_id in result.artifact_ids:
                artifact = scenario.artifacts.get(artifact_id)
                if artifact and artifact.kind == "study_validation" and artifact.summary.get("location", {}).get("valid") is True:
                    return True
        return False

    @staticmethod
    def _active_job(scenario: Scenario):
        return next((job for job in scenario.jobs.values() if job.status in {"queued", "running"}), None)

    @staticmethod
    def _job_update(job) -> str:
        return (
            f"Data-preparation job {job.id} ({job.kind}) is {job.status}: {job.message or 'waiting to start'}. "
            f"Vaxim is monitoring it and is not accepting new requests. Use /cancel {job.id} to cancel."
        )

    def wait_for_active_job(self) -> None:
        """Keep the interactive prompt closed while data preparation owns it.

        Ctrl+C is the immediate cancellation control; the regular prompt is
        restored after the job becomes terminal.
        """

        active = self._active_job(self.scenario) if self.scenario else None
        if active is None:
            return
        job_id, previous = active.id, None
        while self.scenario is not None:
            job = self.scenario.jobs.get(job_id)
            if job is None:
                return
            if job.status not in {"queued", "running"}:
                completion = self._job_completion(job)
                if completion:
                    print(completion)
                return
            update = self._job_update(job)
            if update != previous:
                print(update)
                previous = update
            try:
                time.sleep(.5)
            except KeyboardInterrupt:
                self.jobs.cancel(self.scenario, job.id)
                print(f"Cancelled {job.kind} job {job.id}.")
                return

    def _job_completion(self, job) -> str:
        if job.status == "cancelled":
            return f"{job.kind} was cancelled. No later pipeline stages were run."
        if job.status == "failed":
            return f"{job.kind} failed: {job.error or job.message}. Inspect /job {job.id} before retrying."
        artifacts = [self.scenario.artifacts[item] for item in job.artifact_ids if item in self.scenario.artifacts] if self.scenario else []
        paths = ", ".join(path for artifact in artifacts for path in artifact.paths.values()) or "no output paths recorded"
        if job.kind == "build_synthetic_population" and self.scenario is not None:
            return self.master.population_plan_handoff(self.scenario, outputs=paths)
        result = AgentResult(
            summary=(
                f"Managed job completed: {job.message} Outputs: {paths}. "
                "Summarize what is complete and state the next user-controlled Vaxim step."
            ), artifact_ids=list(job.artifact_ids), job_ids=[job.id],
        )
        return self.master.respond("The managed Vaxim job has completed; provide the user handoff.", self.scenario, [result]) if self.scenario else job.message

    def _command(self, message: str) -> str:
        command, _, remainder = message.partition(" ")
        command, remainder = command.casefold(), remainder.strip()
        if command == "/help":
            return HELP
        if command == "/new":
            values = {
                match.group(1): match.group(2).strip('"')
                for match in re.finditer(r"([A-Za-z_]+)=(\"[^\"]*\"|\S+)", remainder)
            }
            self.scenario = Scenario()
            for field in ("city", "state", "outbreak"):
                if field in values:
                    setattr(self.scenario.request, field, values[field])
            self.scenario.request = self.scenario.request.model_validate(self.scenario.request.model_dump())
            self.store.save(self.scenario)
            return f"Scenario: {self.scenario.scenario_id}"
        if command == "/resume":
            if not remainder:
                return "Usage: /resume <scenario-id>"
            self.scenario = self.store.load(remainder.strip('"'))
            return f"Resumed scenario: {self.scenario.scenario_id}"
        scenario = self._require_scenario()
        if command == "/cancel":
            if not remainder:
                active = self._active_job(scenario)
                if active is None:
                    return "No active job to cancel."
                remainder = active.id
            try:
                job = self.jobs.cancel(scenario, remainder)
            except Exception as exc:
                return f"Cannot cancel job: {exc}"
            return f"Cancelled {job.kind} job {job.id}."
        if command == "/status":
            return f"Scenario: {scenario.scenario_id}\nSelected candidate: {scenario.selected_candidate_id or '(none)'}\nArtifacts: {len(scenario.artifacts)}\nCandidates: {len(scenario.candidates)}\nJobs: {len(scenario.jobs)}"
        if command == "/artifacts":
            return "\n".join(f"{item.id} | {item.kind} | {item.producer} | {item.paths}" for item in scenario.artifacts.values()) or "No artifacts."
        if command == "/jobs":
            return "\n".join(f"{job.id} | {job.kind} | {job.status} | {job.message}" for job in scenario.jobs.values()) or "No jobs."
        if command == "/job":
            if not remainder:
                return "Usage: /job <id>"
            job = scenario.jobs.get(remainder)
            return job.model_dump_json(indent=2) if job else f"Unknown job {remainder!r}."
        if command == "/show" and remainder.casefold() == "candidates":
            return candidate_table(scenario)
        if command == "/select":
            if not remainder:
                return "Usage: /select <candidate-id>"
            candidate = scenario.select_candidate(remainder)
            self.store.save(scenario)
            return f"Selected candidate: {candidate.id}. No routing or simulation was started."
        if command in {"/population", "/mobility", "/triangle", "/route", "/train-behavior", "/simulate-uptake"}:
            if not remainder:
                return f"Usage: {command} <request.json>"
            try:
                payload = json.loads(Path(remainder.strip('"')).read_text(encoding="utf-8"))
                if command == "/population":
                    job = self.operations.queue_population(scenario, PopulationRequest.model_validate(payload))
                elif command == "/mobility":
                    job = self.operations.queue_mobility(scenario, MobilityRequest.model_validate(payload))
                elif command == "/triangle":
                    job = self.operations.queue_triangle(scenario, TriangleRequest.model_validate(payload))
                elif command == "/route":
                    job = self.operations.queue_route(scenario, RouteRequest.model_validate(payload))
                elif command == "/train-behavior":
                    job = self.operations.queue_behavior_training(
                        scenario, population_csv=payload["population_csv"], output_dir=payload["output_dir"],
                        campaign_horizon_days=int(payload.get("campaign_horizon_days", 30)), seed=int(payload.get("seed", 0)),
                    )
                else:
                    job = self.operations.queue_uptake(scenario, UptakeRequest.model_validate(payload))
            except Exception as exc:
                return f"Cannot queue {command}: {type(exc).__name__}: {exc}"
            self.store.save(scenario)
            return f"Queued {job.kind}: {job.id}. Use /job {job.id} or /jobs to inspect it."
        return "Unknown command. Use /help."


def main() -> None:
    parser = argparse.ArgumentParser(description="Vaxim's user-directed master-agent terminal")
    parser.add_argument("--scenarios-dir", default=os.getenv("VAXIM_SCENARIOS_DIR", ".vaxim/scenarios"))
    parser.add_argument("--resume", metavar="SCENARIO_ID")
    parser.add_argument("--once", metavar="MESSAGE")
    args = parser.parse_args()
    terminal = MasterTerminal(ScenarioStore(args.scenarios_dir))
    if args.resume:
        terminal.execute(f"/resume {args.resume}")
    if args.once:
        if terminal.scenario is None:
            terminal.execute("/new")
        print(terminal.execute(args.once))
        return
    if terminal.scenario is None:
        print("Vaxim master terminal. Start with /new city=... state=... outbreak=...; /help lists controls.")
    while True:
        try:
            message = input("vaxim> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); return
        if message.casefold() in {"/exit", "exit", "quit"}:
            return
        try:
            response = terminal.execute(message)
        except Exception as exc:
            response = f"Cannot run: {type(exc).__name__}: {exc}"
        if response:
            print(response)
        if terminal.scenario is not None and terminal._active_job(terminal.scenario) is not None:
            terminal.wait_for_active_job()


if __name__ == "__main__":
    main()
