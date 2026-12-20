"""Master-only terminal for user-directed Vaxim scenarios."""

from __future__ import annotations

import argparse
import csv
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
    from vaxim.deployment.commands import CommandAdapter
    from vaxim.deployment.gemini import GeminiLLM
    from vaxim.deployment.jobs import ManagedJobRunner
    from vaxim.deployment.operations import MasterOperations
    from vaxim.deployment.operations import MobilityRequest, PopulationRequest, RouteRequest, UptakeRequest
    from vaxim.deployment.scenario import Scenario, ScenarioStore
    from vaxim.deployment.runtime import AgentContext, ScenarioToolRegistry
    from vaxim.deployment.supervisor import AutonomousSupervisor
else:
    from .agents import AgentResult, MasterAgent
    from .candidates import candidate_table
    from .commands import CommandAdapter
    from .gemini import GeminiLLM
    from .jobs import ManagedJobRunner
    from .operations import MasterOperations
    from .operations import MobilityRequest, PopulationRequest, RouteRequest, UptakeRequest
    from .scenario import Scenario, ScenarioStore
    from .runtime import AgentContext, ScenarioToolRegistry
    from .supervisor import AutonomousSupervisor


HELP = """Commands:
  /new [city=... state=... outbreak=...]   start a scenario
  /resume <scenario-id>                    resume a saved scenario
  /status | /artifacts | /jobs | /job <id> inspect shared state
  /cancel <job-id>                           cancel active work
  /show candidates | /select <candidate-id> inspect/select a plan
  /population <request.json> | /mobility <request.json> | /triangle <request.json>
  /route <request.json> | /train-behavior <request.json>
  /link-abm <behavior-model.json>            register a proxy model and create an uptake request
  /simulate-uptake <request.json>          queue explicit background work
  /help | /exit

All other messages go to the master agent. The master may dispatch internal
specialists for that request, but never selects a plan or starts unrelated work.
"""


class MasterTerminal:
    def __init__(
        self,
        store: ScenarioStore,
        master: MasterAgent | None = None,
        *,
        use_llm: bool = True,
        open_visualizations: bool = True,
        job_event_sink=None,
    ) -> None:
        # Groq handles normal requests; Gemini is only invoked if Groq fails.
        # Dispatch falls back to keyword recovery only if all model providers fail.
        llm = GeminiLLM() if use_llm else None
        self.store, self.master = store, master or MasterAgent(llm=llm)
        self.jobs = ManagedJobRunner(store, event_sink=job_event_sink)
        self.operations = MasterOperations(self.jobs, open_visualizations=open_visualizations)
        self.registry = self.master.registry if hasattr(self.master, "registry") else ScenarioToolRegistry()
        self.command_adapter = CommandAdapter(self.registry)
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
        # One schema-constrained model call selects specialists and extracts
        # only user-authored intent. Specialists then use the shared guarded
        # registry; the terminal remains transport and persistence glue.
        intent = self.master.extract_turn_intent(message, scenario)
        context = AgentContext(
            scenario=scenario, store=self.store, operations=self.operations, jobs=self.jobs,
            user_message=message, llm=self.master.llm, registry=self.registry,
            status_callback=self.master.status_callback,
            behavior_model_resolver=self._find_behavior_model,
        )
        results = self.master.dispatch(message, scenario, intent=intent, context=context)

        # Completed ABM evidence and unsupported-result refusals are
        # deterministic safety responses and take precedence over composition.
        # A newly queued route or simulation must take precedence over a
        # completed ABM's older result summary.
        site_answer = None if any(result.job_ids for result in results) else self._abm_site_answer(message, scenario)
        if site_answer is not None:
            scenario.append_history("master", site_answer)
            self.store.save(scenario)
            return site_answer
        unavailable_abm_answer = None if any(result.job_ids for result in results) else self._abm_result_unavailable_answer(message, scenario)
        if unavailable_abm_answer is not None:
            # Site-uptake questions must never fall through to the conversational
            # model without an ABM artifact.  A placement-profile identifier is
            # not a provider/site utilization observation.
            scenario.append_history("master", unavailable_abm_answer)
            self.store.save(scenario)
            return unavailable_abm_answer
        response = self.master.respond(message, scenario, results)
        self.store.save(scenario)
        return response

    def execute_autonomous(self, message: str, *, progress_note=None) -> str:
        """Run one bounded autonomous browser turn.

        Slash commands retain their established immediate terminal semantics.
        Natural-language browser prompts run through the five-cycle supervisor;
        the ordinary terminal remains useful for manually managed jobs.
        """

        message = message.strip()
        if not message or message.startswith("/"):
            return self.execute(message)
        if self.scenario is None:
            self.scenario = Scenario()
        scenario = self._require_scenario()
        active = self._active_job(scenario)
        if active is not None:
            return self._job_update(active)
        return AutonomousSupervisor(
            master=self.master,
            scenario=scenario,
            store=self.store,
            operations=self.operations,
            jobs=self.jobs,
            registry=self.registry,
            behavior_model_resolver=self._find_behavior_model,
            progress_note=progress_note,
            final_response=self._autonomous_result_evidence,
        ).run(message)

    @staticmethod
    def _autonomous_result_evidence(message: str, scenario: Scenario) -> str | None:
        """Give the conversational model joint result evidence, not an either/or answer."""
        if re.search(r"infect|seird|without.{0,20}plan|disease", message, re.I):
            comparison = next((artifact for artifact in reversed(list(scenario.artifacts.values()))
                               if artifact.kind == "infection_comparison"
                               and artifact.summary.get("candidate_id") == scenario.selected_candidate_id), None)
            if comparison is not None:
                return "Answer from the latest recorded infection_comparison artifact for the selected candidate, including paired differences and uncertainty. Its full measured summary is in the artifact inventory."
        if not re.search(r"rank|popular|demograph|access|simulat|uptake|sites?", message, re.I):
            return None
        for artifact in reversed(list(scenario.artifacts.values())):
            if artifact.kind != "uptake_simulation":
                continue
            if artifact.summary.get("candidate_id") not in (None, scenario.selected_candidate_id):
                continue
            path = artifact.paths.get("uptake_summary") or artifact.paths.get("summary")
            if not path or not Path(path).is_file():
                continue
            try:
                summary = json.loads(Path(path).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            arrivals = summary.get("site_arrivals", {})
            ordered = sorted(arrivals, key=lambda site: -float(arrivals[site].get("vaccinated", 0)))
            total = sum(float(arrivals[site].get("vaccinated", 0)) for site in ordered)
            labels = {item["outlet_id"]: item.get("label") for item in summary.get("outlets", [])}
            route = next((item for item in reversed(list(scenario.routes.values()))
                          if item.candidate_id == scenario.selected_candidate_id), None)
            evidence = {
                "candidate": scenario.selected_candidate_id,
                "route_feasibility": route.feasibility if route else None,
                "interpretation": "Relative synthetic uptake, not observed popularity or an exact forecast. Group-normalized rates measure access more meaningfully than raw counts.",
                "site_ranking": [{"site_id": site, "site": labels.get(site) or MasterTerminal._site_label(site, scenario),
                                  "share_of_simulated_vaccinations": float(arrivals[site].get("vaccinated", 0)) / total if total else 0}
                                 for site in ordered],
                "campaign_uptake_rate_by_demographic": summary.get("campaign_uptake_rate_by_demographic", {}),
                "metrics": summary.get("metrics", {}),
                "site_capacity": summary.get("site_capacity", {}),
            }
            from .demo_cache import enabled
            if enabled():
                demographics = dict(evidence["campaign_uptake_rate_by_demographic"])
                tracts = demographics.pop("tract_geoid", {})
                if tracts:
                    ordered_tracts = sorted(tracts, key=tracts.get)
                    demographics["lowest_and_highest_tract_rates"] = {
                        key: tracts[key] for key in dict.fromkeys(ordered_tracts[:3] + ordered_tracts[-3:])
                    }
                evidence["campaign_uptake_rate_by_demographic"] = demographics
            return json.dumps(evidence)
        return None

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

    @classmethod
    def _resolved_routing_request(cls, message: str, scenario: Scenario, intent) -> tuple[str | None, int | None]:
        """Resolve an explicit routing request before generic fleet setup.

        Structured extraction is authoritative. Lexical recovery is used only
        when no provider successfully parsed the turn, and can only reuse a
        selected candidate or one explicitly named by the user.
        """

        explicit_route = not intent.model_parsed and bool(re.search(r"\b(?:route|routing|reroute|schedule)\b", message, re.I))
        routing_requested = bool(intent.routing_requested or explicit_route)
        if not routing_requested:
            # Legacy confirmation language is only needed offline, when no
            # structured model successfully parsed the turn.
            candidate_id = cls._routing_triangle_selection(message, scenario) if not intent.model_parsed else None
            return candidate_id, cls._requested_route_van_count(message) if candidate_id else None
        candidate_id = intent.route_candidate_id if intent.route_candidate_id in scenario.candidates else None
        if candidate_id is None and not intent.model_parsed:
            candidate_id = cls._routing_triangle_selection(message, scenario)
        if candidate_id is None and scenario.selected_candidate_id in scenario.candidates:
            candidate_id = scenario.selected_candidate_id
        if candidate_id is None:
            return None, None
        return candidate_id, intent.route_van_count or (cls._requested_route_van_count(message) if not intent.model_parsed else None)

    @staticmethod
    def _requested_route_van_count(message: str) -> int | None:
        """Extract an explicit fleet override for a routing request only."""
        if not re.search(r"\b(?:route|routing|schedule|vans?)\b", message, re.I):
            return None
        match = re.search(r"\b(?:using|with|for|my)\s+(\d{1,2})\s*(?:mobile\s+)?vans?\b", message, re.I)
        if match is None:
            words = {
                "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
            }
            word_match = re.search(r"\b(?:using|with|for|my)\s+(one|two|three|four|five|six|seven|eight|nine|ten)\s+(?:mobile\s+)?vans?\b", message, re.I)
            return words.get(word_match.group(1).casefold()) if word_match else None
        count = int(match.group(1))
        return count if count >= 1 else None

    @staticmethod
    def _natural_abm_setup_requested(message: str) -> bool:
        """Recognize all ordinary ways a user asks to run the site ABM."""
        text = message.casefold()
        explicit_run = bool(re.search(
            r"\b(?:link|connect|run|start|simulate)\s+(?:the\s+)?(?:abm|simulation|uptake|site\s+simulation)\b",
            text,
        ))
        popularity_ranking = bool(re.search(
            r"\b(?:rank|compare)\b.{0,60}\b(?:popularity|uptake|attendance)\b.{0,60}\bsites?\b",
            text,
        ))
        return explicit_run or popularity_ranking

    @staticmethod
    def _find_behavior_model(scenario: Scenario) -> Path | None:
        """Prefer a scenario-linked model, then the locally trained proxy artifact."""
        for artifact in reversed(list(scenario.artifacts.values())):
            model = artifact.paths.get("model") if artifact.kind == "vaccination_behavior_model" else None
            if model and Path(model).is_file():
                return Path(model)
        trained = sorted(Path("training/artifacts").glob("*/vaccination_behavior_model.json"),
                         key=lambda path: path.stat().st_mtime, reverse=True)
        return trained[0] if trained else None

    @staticmethod
    def _abm_site_answer(message: str, scenario: Scenario) -> str | None:
        """Answer ordinary site questions from the latest completed ABM output."""
        if not re.search(r"\b(?:site|uptake|arrival|capacity|vaccinat|unmet|tract|demographic)\b", message, re.I):
            return None
        # The standalone simulator calls this file ``summary``; the integrated
        # nine-seed workflow records it as ``uptake_summary``.  Both are valid
        # completed uptake artifacts.
        summary_path = next((
            artifact.paths.get("summary") or artifact.paths.get("uptake_summary")
            for artifact in reversed(list(scenario.artifacts.values()))
            if artifact.kind == "uptake_simulation"
            and (artifact.paths.get("summary") or artifact.paths.get("uptake_summary"))
        ), None)
        if not summary_path or not Path(summary_path).is_file():
            return None
        try:
            summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
            metrics, arrivals = summary["metrics"], summary.get("site_arrivals", {})
        except (OSError, ValueError, KeyError, TypeError):
            return None
        vaccinated = float(metrics.get("vaccinated", {}).get("mean", 0))
        unmet = float(metrics.get("unmet_capacity", {}).get("mean", 0))
        no_visit = float(metrics.get("no_visit", {}).get("mean", 0))
        ranked = sorted(arrivals.items(), key=lambda item: (-float(item[1].get("vaccinated", 0)), item[0]))
        selected = scenario.candidates.get(scenario.selected_candidate_id or "")
        location_ids = {
            site_id: index for index, site_id in enumerate(sorted(selected.site_ids), start=1)
        } if selected else {}
        labels = {
            site: f"Location {location_ids[site]}" if site in location_ids
            else MasterTerminal._site_label(site, scenario)
            for site, _ in ranked
        }
        question = message.casefold()
        if re.search(r"\b(?:unmet|capacity|bottleneck|full)\b", question):
            if unmet <= 0:
                return (
                    f"For {scenario.selected_candidate_id or 'the selected plan'}, the synthetic scenario shows no "
                    "network-level capacity shortfall. No site is identified as a capacity bottleneck in this run. "
                    "This is a relative synthetic finding, not an operational guarantee."
                )
            utilization = summary.get("site_capacity", {})
            ranked_utilization = sorted(utilization.items(), key=lambda item: (-float(item[1].get("utilization", 0)), item[0]))
            if ranked_utilization:
                leading = labels.get(ranked_utilization[0][0], MasterTerminal._site_label(ranked_utilization[0][0], scenario))
                return (
                    f"The synthetic scenario shows network-level capacity pressure. {leading} has the highest relative "
                    "capacity utilization and is the first site to review. Unmet visits are modeled at network level, "
                    "so they are not attributed to a single site."
                )
            return (
                "The synthetic scenario shows network-level capacity pressure, but this legacy result lacks the "
                "per-site utilization detail needed to rank bottlenecks. Rerun the ABM to generate it."
            )
        if re.search(r"\b(?:tract|demographic|age|race|ethnicity)\b", question):
            counts = summary.get("vaccinations_by_demographic", {})
            rates = summary.get("campaign_uptake_rate_by_demographic", {})
            requested_fields: list[str] = []
            if re.search(r"\btract\b", question):
                requested_fields.append("tract_geoid")
            if re.search(r"\bage(?:[- ]?group)?\b", question):
                requested_fields.append("age_group")
            if re.search(r"\b(?:race|ethnicity)\b", question):
                requested_fields.append("race_ethnicity")
            if not requested_fields:
                requested_fields = ["tract_geoid", "age_group", "race_ethnicity"]

            labels = {
                "tract_geoid": "tract", "age_group": "age group", "race_ethnicity": "race/ethnicity",
            }
            findings: list[str] = []
            has_rate = False
            for field in requested_fields:
                values = rates.get(field) or counts.get(field, {})
                if not values:
                    continue
                leading = max(values, key=values.get)
                if field == "tract_geoid":
                    group_label = f"Census tract {leading}" if leading != "unknown" else "tract not recorded"
                elif field == "race_ethnicity":
                    group_label = leading.replace("_", " ")
                else:
                    group_label = leading
                has_rate = has_rate or bool(rates.get(field))
                measure = "modeled campaign uptake rate" if rates.get(field) else "completed simulated-vaccination volume"
                findings.append(f"{labels[field].capitalize()}: **{group_label}** has the highest {measure}.")
            if not findings:
                return "This simulation did not produce the requested demographic breakdown."
            legacy_note = " This older run records volumes rather than group-normalized rates; rerun the ABM for an access-rate comparison." if not has_rate else ""
            return (
                "Synthetic uptake pattern summary:\n\n- " + "\n- ".join(findings)
                + legacy_note
                + " These are modeled directional patterns, not observed uptake or population estimates."
            )
        if not re.search(r"\b(?:site|uptake|arrival|vaccinat|most|highest|lowest)\b", question):
            return (
                "I can compare relative site uptake, capacity pressure, and tract or demographic patterns from the "
                "synthetic ABM. Ask, for example, which site has the highest relative uptake or whether capacity is constrained."
            )
        if not ranked:
            site_pattern = "The simulation recorded no site arrivals."
        elif len(ranked) == 1:
            site_pattern = f"{labels[ranked[0][0]]} is the only modeled site with uptake."
        else:
            leading = labels[ranked[0][0]]
            trailing = labels[ranked[-1][0]]
            middle = ", ".join(labels[site] for site, _ in ranked[1:-1])
            site_pattern = f"{leading} has the highest relative simulated uptake, while {trailing} has the lowest."
            if middle:
                site_pattern += f" {middle} fall between those endpoints."
        capacity_pattern = "The scenario shows capacity pressure somewhere in the network." if unmet > 0 else "The configured capacity appears sufficient in this scenario."
        attendance_pattern = "Non-attendance is the larger modeled constraint than completed uptake." if no_visit > vaccinated else "Completed uptake is at least as prominent as modeled non-attendance."
        if re.search(r"\b(?:rank|ranking|popularity|compare)\b", question) and ranked:
            ranking = "; ".join(f"{index}. {labels[site]}" for index, (site, _) in enumerate(ranked, start=1))
            return (
                f"Synthetic site-popularity ranking for {scenario.selected_candidate_id or 'the selected plan'}: "
                f"{ranking}. {capacity_pattern} {attendance_pattern} This ordering is a relative simulated "
                "pattern, not observed utilization or an uptake forecast."
            )
        return (
            f"Synthetic ABM trend for {scenario.selected_candidate_id or 'the selected plan'}: {site_pattern} "
            f"{capacity_pattern} {attendance_pattern} These are relative synthetic patterns, not observed uptake forecasts."
        )

    @staticmethod
    def _abm_result_unavailable_answer(message: str, scenario: Scenario) -> str | None:
        """Refuse unsupported site-uptake claims before they reach the LLM."""

        asks_for_uptake_result = bool(re.search(
            r"\b(?:uptake|popularity|arrival|attendance|capacity|unmet)\b", message, re.I,
        ))
        asks_for_site_comparison = bool(re.search(r"\bsites?\b", message, re.I)) and bool(re.search(
            r"\b(?:rank|compare|most|highest|lowest)\b", message, re.I,
        ))
        if not (asks_for_uptake_result or asks_for_site_comparison):
            return None
        has_summary = any(
            artifact.kind == "uptake_simulation"
            and (summary := artifact.paths.get("summary") or artifact.paths.get("uptake_summary"))
            and Path(summary).is_file()
            for artifact in scenario.artifacts.values()
        )
        if has_summary:
            return None
        candidate = scenario.selected_candidate_id
        scope = f" for {candidate}" if candidate else ""
        return (
            f"There is no completed site-level uptake simulation{scope}, so I cannot report or rank site popularity. "
            "I have not pulled live county vaccination figures or observed provider/site uptake data. "
            "A label such as triangle_01 is a placement profile, not a clinic-utilization record. "
            "To compare sites, select a plan, link the synthetic behavior proxy, review its capacities, and explicitly run "
            "/simulate-uptake; the resulting ranking will be labeled synthetic and relative."
        )

    @staticmethod
    def _site_label(site_id: str, scenario: Scenario) -> str:
        """Resolve an internal OSM identifier to a stable user-facing site label."""
        county, state = scenario.request.city, scenario.request.state
        if county and state:
            key = f"{county}_{state}".replace(" ", "_")
            parking = Path("data") / "web" / "osm" / f"{key}_parking_locations.csv"
            if parking.is_file():
                with parking.open(newline="", encoding="utf-8-sig") as handle:
                    rows = {row.get("source_id", ""): row for row in csv.DictReader(handle)}
                row = rows.get(site_id)
                if row:
                    label = (row.get("name") or row.get("operator") or "").strip()
                    if label:
                        return label
        return "Unnamed MUA parking site"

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
    def _has_usable_population(scenario: Scenario) -> bool:
        """Whether scenario state already has the population needed downstream.

        A later turn can re-validate the same county while adding an outbreak.
        That refresh must not be treated as authorization to replace an already
        prepared population; only an explicit population request may do that.
        """
        return any(
            artifact.kind == "synthetic_population"
            and (population_csv := artifact.paths.get("csv"))
            and Path(population_csv).is_file()
            for artifact in scenario.artifacts.values()
        )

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
        context = AgentContext(
            scenario=scenario, store=self.store, operations=self.operations, jobs=self.jobs,
            user_message=message, llm=self.master.llm, registry=self.registry,
            status_callback=self.master.status_callback,
        )
        return self.command_adapter.execute(command, remainder, context)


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
