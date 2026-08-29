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
        # GeminiLLM itself attempts Gemini first and uses Groq on failure.  It
        # is constructed even when only GROQ_API_KEY is configured; dispatch
        # then falls back to the deterministic parser if neither provider works.
        llm = GeminiLLM() if use_llm else None
        self.store, self.master = store, master or MasterAgent(llm=llm)
        self.jobs = ManagedJobRunner(store, event_sink=job_event_sink)
        self.operations = MasterOperations(self.jobs, open_visualizations=open_visualizations)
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
        # One schema-constrained model call owns intent extraction.  The
        # later master response is a separate natural-language model call.
        intent = self.master.extract_turn_intent(message, scenario)
        results = self.master.dispatch(message, scenario, intent=intent)
        # A completed ABM takes precedence over the shorthand "rank site
        # popularity" request.  Before a run, that wording starts the ABM;
        # afterwards it must answer from the saved artifact rather than queue
        # an identical second run.
        site_answer = self._abm_site_answer(message, scenario)
        if site_answer is not None:
            scenario.append_history("master", site_answer)
            self.store.save(scenario)
            return site_answer
        if self._natural_abm_setup_requested(message):
            try:
                model_path = self._find_behavior_model(scenario)
                if model_path is None:
                    raise FileNotFoundError(
                        "No saved Bayesian proxy model was found. Train one first with the synthetic population."
                    )
                uptake_request = self.operations.link_abm(scenario, model_path)
                payload = json.loads(Path(uptake_request).read_text(encoding="utf-8"))
                job = self.operations.queue_uptake(scenario, UptakeRequest.model_validate(payload))
            except Exception as exc:
                results.append(AgentResult(summary="The ABM uptake simulation was not queued.", blockers=[str(exc)]))
            else:
                response = (
                    f"Linked the saved Bayesian proxy to {scenario.selected_candidate_id} and started the site-level "
                    f"uptake simulation ({job.id}). I’ll use its site arrivals, vaccinations, capacity shortfalls, "
                    "travel distances, and demographic/tract results to answer your questions when it finishes."
                )
                scenario.append_history("master", response)
                self.store.save(scenario)
                return response
        unavailable_abm_answer = self._abm_result_unavailable_answer(message, scenario)
        if unavailable_abm_answer is not None:
            # Site-uptake questions must never fall through to the conversational
            # model without an ABM artifact.  A placement-profile identifier is
            # not a provider/site utilization observation.
            scenario.append_history("master", unavailable_abm_answer)
            self.store.save(scenario)
            return unavailable_abm_answer
        selected_triangle, requested_vans = self._resolved_routing_request(message, scenario, intent)
        if selected_triangle is not None:
            try:
                scenario.select_candidate(selected_triangle)
                if requested_vans is None:
                    self.operations.queue_default_route(scenario)
                else:
                    self.operations.queue_default_route(scenario, van_count=requested_vans)
            except Exception as exc:
                results.append(AgentResult(summary="The routing plan was not queued.", blockers=[str(exc)]))
            else:
                results.append(AgentResult(summary=(
                    f"Selected {selected_triangle} and started its routing plan with "
                    f"{requested_vans if requested_vans is not None else 'the profile-default'} vans and the default healthcare depots. "
                    "Vaxim will calculate road routes, create the schedule, and open the interactive route map when it finishes."
                )))
                response = self.master.respond(message, scenario, results)
                self.store.save(scenario)
                return response
        van_count = self.master.record_mobile_van_count(message, scenario)
        planning_request = self._planning_request_for(message, scenario)
        if (
            van_count is not None
            and planning_request is None
            and not scenario.candidates
            and any(artifact.kind == "synthetic_population" for artifact in scenario.artifacts.values())
        ):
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
        if (
            self._population_build_requested(message, scenario)
            or (
                self._has_new_valid_location(results, scenario)
                and not self._has_usable_population(scenario)
            )
        ):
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

    @classmethod
    def _resolved_routing_request(cls, message: str, scenario: Scenario, intent) -> tuple[str | None, int | None]:
        """Resolve an explicit routing request before generic fleet setup.

        Structured extraction is authoritative.  The lexical check is a narrow
        recovery guard for an omitted model action flag: it requires an actual
        routing verb and can only reuse an already selected candidate or a
        candidate explicitly named in the message.  It cannot select a plan.
        """

        explicit_route = bool(re.search(r"\b(?:route|routing|reroute|schedule)\b", message, re.I))
        routing_requested = bool(intent.routing_requested or explicit_route)
        if not routing_requested:
            # Legacy confirmation language is only needed offline, when no
            # structured model successfully parsed the turn.
            candidate_id = cls._routing_triangle_selection(message, scenario) if not intent.model_parsed else None
            return candidate_id, cls._requested_route_van_count(message) if candidate_id else None
        candidate_id = intent.route_candidate_id if intent.route_candidate_id in scenario.candidates else None
        if candidate_id is None:
            candidate_id = cls._routing_triangle_selection(message, scenario)
        if candidate_id is None and scenario.selected_candidate_id in scenario.candidates:
            candidate_id = scenario.selected_candidate_id
        if candidate_id is None:
            return None, None
        return candidate_id, intent.route_van_count or cls._requested_route_van_count(message)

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
            groups = summary.get("vaccinations_by_demographic", {})
            field = next((name for name in ("tract_geoid", "age_group", "race_ethnicity") if name.replace("_", " ") in question or name.split("_")[0] in question), "tract_geoid")
            values = groups.get(field, {})
            if not values:
                return "This simulation did not produce the requested demographic breakdown."
            leading = max(values, key=values.get)
            group_label = "an unnamed census tract" if field == "tract_geoid" else leading
            return (
                f"In this synthetic scenario, {group_label} has the highest relative modeled uptake for the requested "
                f"{field.replace('_', ' ')} grouping. Treat this as a directional access pattern, not a population estimate."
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
        if command == "/link-abm":
            if not remainder:
                return "Usage: /link-abm <behavior-model.json>"
            try:
                request_path = self.operations.link_abm(scenario, remainder.strip('"'))
            except Exception as exc:
                return f"Cannot link ABM: {type(exc).__name__}: {exc}"
            self.store.save(scenario)
            return (
                f"Linked the Bayesian proxy to {scenario.selected_candidate_id} and wrote {request_path}. "
                "Review each outlet's daily_capacity/open_days, then run /simulate-uptake with that file."
            )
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
