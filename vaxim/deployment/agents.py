"""Internal specialists and the user-facing master dispatcher.

Specialists return structured results and never converse directly with a user.
The master is intentionally a dispatcher, not a decision maker: it may choose
which tools are relevant to the user's message but cannot select a candidate or
begin work beyond that message.
"""

from __future__ import annotations

from contextlib import redirect_stderr
import difflib
import io
import re
from pathlib import Path
from typing import Callable, Iterable, Protocol

from pydantic import BaseModel, Field, PrivateAttr

from .candidates import candidate_table, import_frontier_csv
from .scenario import Artifact, Scenario
from .validation import VaccineEligibilityChecker


class AgentResult(BaseModel):
    summary: str
    artifact_ids: list[str] = Field(default_factory=list)
    job_ids: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)
    provenance: list[dict[str, str]] = Field(default_factory=list)


class DispatchDecision(BaseModel):
    """The master model may choose specialists, never policy or tool inputs."""

    agents: list[str] = Field(default_factory=list)


class IntakeFacts(BaseModel):
    """Only user-stated context extracted from a first terminal message."""

    city: str | None = None
    state: str | None = None
    outbreak: str | None = None


class TurnIntent(IntakeFacts):
    """Strict, user-authored operational intent for one conversational turn."""

    routing_requested: bool = False
    route_candidate_id: str | None = None
    route_van_count: int | None = Field(default=None, ge=1, le=99)
    agents: list[str] = Field(default_factory=list)
    _model_parsed: bool = PrivateAttr(default=False)

    @property
    def model_parsed(self) -> bool:
        return self._model_parsed


class SpecialistAgent(Protocol):
    name: str

    def matches(self, message: str, scenario: Scenario) -> bool: ...
    def handle(self, message: str, scenario: Scenario) -> AgentResult: ...


class ResearchAgent:
    name = "research"

    def matches(self, message: str, _scenario: Scenario) -> bool:
        return bool(re.search(r"\b(research|investigat\w*|evidence|outbreak|source|citation)\b", message, re.I))

    def handle(self, _message: str, scenario: Scenario) -> AgentResult:
        missing = scenario.request.missing_required_fields()
        if missing:
            return AgentResult(summary="Research was not started.", blockers=["Scenario is missing: " + ", ".join(missing), "Use /new with city, state, and outbreak, then ask a research question."])
        return AgentResult(summary=f"Research request recorded for {scenario.request.outbreak} in {scenario.request.city}, {scenario.request.state}. No candidate or deployment action was selected.")


class ValidationAgent:
    """Read-only validation before a disease/location becomes a Vaxim study."""

    name = "validation"

    def __init__(self, checker: VaccineEligibilityChecker | None = None) -> None:
        self.checker = checker or VaccineEligibilityChecker()

    def matches(self, _message: str, scenario: Scenario) -> bool:
        if not (scenario.request.city and scenario.request.state):
            return False
        target = f"{scenario.request.city}, {scenario.request.state}"
        disease = (scenario.request.outbreak or "").casefold()
        return not any(
            artifact.kind == "study_validation"
            and artifact.summary.get("location", {}).get("name") == target
            and artifact.summary.get("disease", {}).get("disease") == disease
            for artifact in scenario.artifacts.values()
        )

    def handle(self, _message: str, scenario: Scenario) -> AgentResult:
        city, state, disease = scenario.request.city, scenario.request.state, scenario.request.outbreak
        assert city and state
        location_valid = self.checker.validate_location(city, state)
        fact = self.checker.vaccine_fact(disease) if disease else None
        summary = {
            "location": {"name": f"{city}, {state}", "valid": location_valid, "source": "OpenStreetMap Nominatim"},
            "disease": fact or {"disease": (disease or "").casefold(), "recognized": False},
        }
        artifact = scenario.add_artifact(Artifact(
            kind="study_validation", producer=self.name, summary=summary,
            provenance=[{"location_source": "https://nominatim.openstreetmap.org/"}],
        ))
        if not location_valid:
            return AgentResult(
                summary=f"I could not validate {city}, {state} as a U.S. county/city.", artifact_ids=[artifact.id],
                blockers=["Please provide a valid U.S. county or city and two-letter state code before research or planning."],
            )
        if not disease:
            return AgentResult(
                summary=f"Validated {city}, {state} as the county-level study area.", artifact_ids=[artifact.id],
            )
        if fact is None:
            return AgentResult(
                summary=f"I could not verify {disease!r} in Vaxim's infectious-disease vaccine registry.", artifact_ids=[artifact.id],
                blockers=["Please confirm the disease name; no vaccination plan will be started until it is validated."],
            )
        if not fact["has_vaccine"]:
            return AgentResult(
                summary=f"{city}, {state} is valid and {fact['disease'].upper()} is infectious, but no preventive vaccine is currently available.",
                artifact_ids=[artifact.id], blockers=["Vaxim cannot create a vaccination deployment plan for this disease."],
                provenance=[{"disease_source": fact["source"]}],
            )
        return AgentResult(
            summary=f"Validated {city}, {state}; {fact['disease']} is infectious and has a preventive vaccine.",
            artifact_ids=[artifact.id], provenance=[{"disease_source": fact["source"]}],
        )


class DataAgent:
    name = "data"

    def matches(self, message: str, _scenario: Scenario) -> bool:
        return bool(re.search(r"\b(population|mobility|poi|download|data|county)\b", message, re.I))

    def handle(self, _message: str, scenario: Scenario) -> AgentResult:
        return AgentResult(summary="Data preparation is the next dependency for a placement frontier. It has not started: population and mobility builds require an explicit managed-job request, preserving user control.", provenance=[{"scenario_id": scenario.scenario_id}])


class OptimizationAgent:
    name = "optimize"

    def matches(self, message: str, _scenario: Scenario) -> bool:
        return bool(re.search(r"\b(optimi[sz]\w*|triangle|frontier|candidate|pareto|mua|vaccination plan|placement plan)\b", message, re.I))

    def handle(self, message: str, scenario: Scenario) -> AgentResult:
        # An imported frontier is a safe, explicit way to join existing module
        # output to the terminal without parsing arbitrary shell commands.
        match = re.search(r"(?:import\s+)?(?:frontier|triangle)\s+([^\s]+\.csv)", message, re.I)
        if match:
            path = Path(match.group(1).strip('"'))
            source = "triangle" if "triangle" in message.casefold() else "routine"
            candidates = import_frontier_csv(scenario, path, source=source)
            return AgentResult(summary=f"Imported {len(candidates)} selectable {source} candidates. Use /show candidates, then /select <candidate-id>.", artifact_ids=[candidates[0].artifact_id] if candidates else [])
        if re.search(r"\b(best|recommend|choose|pick)\b", message, re.I):
            return AgentResult(summary="The optimizer will not choose a policy for you; it presents coverage, MUA/P-access, and resource trade-offs in the plan triangle map.")
        return AgentResult(summary="Candidate planning runs the optimizer when prepared population and weekly-mobility inputs are available. It produces the plan triangle map directly; no manual placement-candidate list is needed.")


class RoutingAgent:
    name = "route"

    def matches(self, message: str, _scenario: Scenario) -> bool:
        return bool(re.search(r"\b(route|routing|schedule|van trip)\b", message, re.I))

    def handle(self, _message: str, scenario: Scenario) -> AgentResult:
        if scenario.selected_candidate_id is None:
            return AgentResult(summary="Routing was not started.", blockers=["No candidate is selected. Use /show candidates, then /select <candidate-id>."])
        return AgentResult(summary=f"Routing agent selected for {scenario.selected_candidate_id}. A routing job requires explicit depot, capacity, date, and horizon inputs; no sites were changed.")


class ABMAgent:
    name = "abm"

    def matches(self, message: str, _scenario: Scenario) -> bool:
        return bool(re.search(r"\b(abm|simulat\w*|uptake|capacity|queue|attendance|unmet demand)\b", message, re.I))

    def handle(self, _message: str, scenario: Scenario) -> AgentResult:
        if scenario.selected_candidate_id is None:
            return AgentResult(summary="ABM simulation was not started.", blockers=["Select a candidate before asking plan-specific uptake questions."])
        return AgentResult(summary=f"ABM agent selected for {scenario.selected_candidate_id}. It will evaluate only explicitly requested uptake/capacity scenarios and label results synthetic.")


class ResultsAgent:
    name = "results"

    def matches(self, message: str, scenario: Scenario) -> bool:
        return bool(re.search(r"\b(show|status|artifact|result|compare|selected)\b", message, re.I)) or bool(scenario.candidates and not message.strip())

    def handle(self, _message: str, scenario: Scenario) -> AgentResult:
        return AgentResult(summary=candidate_table(scenario), artifact_ids=[item.artifact_id for item in scenario.candidates.values() if item.artifact_id])


class ContextAgent:
    """Always-dispatched, read-only scenario context for ordinary conversation."""

    name = "context"

    def matches(self, _message: str, _scenario: Scenario) -> bool:
        return True

    def handle(self, _message: str, scenario: Scenario) -> AgentResult:
        return AgentResult(summary=(
            f"Scenario context: outbreak={scenario.request.outbreak or 'unset'}, "
            f"location={scenario.request.city or 'unset'}, {scenario.request.state or 'unset'}, "
            f"selected_candidate={scenario.selected_candidate_id or 'none'}."
        ))


class MasterAgent:
    """The only user-facing agent; dispatches, but does not decide policy."""

    def __init__(
        self,
        specialists: Iterable[SpecialistAgent] | None = None,
        *,
        llm: object | None = None,
        status_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.specialists = list(specialists or (ValidationAgent(), ResearchAgent(), DataAgent(), OptimizationAgent(), RoutingAgent(), ABMAgent(), ResultsAgent(), ContextAgent()))
        self.llm = llm
        self.status_callback = status_callback

    def _status(self, text: str) -> None:
        if self.status_callback is not None:
            self.status_callback(text)

    def _selected_specialists(self, message: str, scenario: Scenario, intent: TurnIntent | None = None) -> list[SpecialistAgent]:
        """Dispatch locally after structured intake extraction.

        The model's schema-listed agents supplement keyword matching for
        conversational phrasing. Specialist dispatch itself cannot launch a
        job; terminal actions retain their explicit intent checks.
        """

        model_agents = set(intent.agents) if intent is not None and intent.model_parsed else set()
        return [agent for agent in self.specialists if agent.matches(message, scenario) or agent.name in model_agents]

    def extract_turn_intent(self, message: str, scenario: Scenario) -> TurnIntent:
        """Use the model as the primary, schema-validated turn parser."""

        fallback = _fallback_intake(message)
        intent = TurnIntent(**fallback.model_dump())
        if self.llm is not None and hasattr(self.llm, "structured"):
            try:
                self._status("Calling AI model")
                extracted = self.llm.structured(
                    "Extract the user's Vaxim intent into the supplied JSON schema. "
                    "Return null/false/[] for every fact or action the user did not explicitly state. "
                    "Do not infer a state from a county name, an outbreak from a vaccination request, "
                    "or a candidate from prior conversation. Preserve county names as the city field; "
                    "normalize a stated U.S. state name or postal abbreviation when clear. Set routing_requested "
                    "only when the user asks to route/schedule vans. Set route_candidate_id only to a candidate "
                    "explicitly named by the user. Extract a plainly stated fleet size regardless of wording, "
                    "including possessives such as 'my two vans'. Agents may contain only: research, data, optimize, "
                    "route, abm, results.\n\n"
                    f"Available candidates: {', '.join(scenario.candidates) or 'none'}; "
                    f"currently selected candidate: {scenario.selected_candidate_id or 'none'}\n"
                    f"User message: {message}",
                    TurnIntent,
                )
                # The deterministic parser fills only omitted intake fields;
                # routing decisions remain model-owned when extraction works.
                intent = TurnIntent(
                    city=_normalize_city(extracted.city) or fallback.city,
                    state=_normalize_state(extracted.state) or fallback.state,
                    outbreak=(extracted.outbreak or fallback.outbreak),
                    routing_requested=extracted.routing_requested,
                    route_candidate_id=extracted.route_candidate_id,
                    route_van_count=extracted.route_van_count,
                    agents=[agent for agent in extracted.agents if agent in {"research", "data", "optimize", "route", "abm", "results"}],
                )
                intent._model_parsed = True
            except Exception:
                # Deterministic extraction is an offline fallback only.
                pass
        return intent

    def record_user_facts(self, message: str, scenario: Scenario, *, intent: TurnIntent | None = None) -> TurnIntent:
        """Persist the intake portion of a previously extracted turn intent."""

        intent = intent or self.extract_turn_intent(message, scenario)
        # A newly stated outbreak is an explicit scope change, so replace the
        # old disease while retaining a previously validated place unless the
        # user starts a fresh scenario.
        update = {
            key: value for key, value in intent.model_dump(include={"city", "state", "outbreak"}).items()
            if value and (getattr(scenario.request, key) is None or key == "outbreak")
        }
        if update:
            scenario.request = scenario.request.model_validate({**scenario.request.model_dump(), **update})
            scenario.touch()
        return intent

    @staticmethod
    def record_mobile_van_count(message: str, scenario: Scenario) -> int | None:
        """Persist a plainly stated fleet size from the planning handoff."""

        match = re.search(r"\b(\d{1,2})\s*(?:mobile\s+)?vans?\b", message, re.I)
        if match is None:
            return None
        count = int(match.group(1))
        if count < 1:
            return None
        scenario.request = scenario.request.model_validate({
            **scenario.request.model_dump(),
            "mobile_units": count,
            "minimum_mobile_units": count,
        })
        scenario.touch()
        return count

    def plan_setup_followup(self, scenario: Scenario, van_count: int) -> str:
        """Keep a partial planning answer in context rather than restarting intake."""

        fallback = (
            f"Got it — I’ll evaluate plans using {van_count} mobile vans. Two quick setup details remain: "
            "should I consider all eligible locations, or do you have depots/sites that must stay fixed? "
            "And should the triangle emphasize broad coverage, underserved/MUA-P access, or fewer resources? "
            "You can answer both in one short message."
        )
        if self.llm is not None:
            prompt = (
                "You are the Vaxim master agent. The user just supplied the requested fleet size after a synthetic "
                "population build. Acknowledge the exact number of mobile vans and ask only these two remaining "
                "planning inputs in one concise reply: whether all eligible locations can be considered or named "
                "depots/sites must be fixed; and whether the plan-triangle should emphasize broad coverage, "
                "underserved/MUA-P access, or fewer resources. Do not reset intake, ask for disease/location, mention "
                "a candidate, select any site, or claim optimization started.\n\n"
                f"Van count: {van_count}; county: {scenario.request.city!r}; state: {scenario.request.state!r}."
            )
            try:
                self._status("Calling AI model")
                with redirect_stderr(io.StringIO()):
                    response = self.llm.text(prompt).strip()
                if response and "candidate" not in response.casefold():
                    scenario.append_history("master", response)
                    return response
            except Exception:
                pass
        scenario.append_history("master", fallback)
        return fallback

    def dispatch(self, message: str, scenario: Scenario, *, intent: TurnIntent | None = None) -> list[AgentResult]:
        """Select specialists relevant to one user-authored message only."""

        self._status("Selecting agent")
        is_first_user_message = not any(item.get("role") == "user" for item in scenario.history)
        self.record_user_facts(message, scenario, intent=intent)
        scenario.append_history("user", message)
        results = [agent.handle(message, scenario) for agent in self._selected_specialists(message, scenario, intent)]
        if not results:
            results = [AgentResult(summary="No specialist was dispatched. Ask about research, data, candidates, routing, ABM uptake, or results; use /help for terminal controls.")]
        if is_first_user_message and scenario.request.city and scenario.request.state and scenario.request.outbreak:
            results.insert(0, AgentResult(summary=(
                f"Thanks - I can help you build a vaccination plan for a {scenario.request.outbreak} "
                f"investigation in {scenario.request.city}, {scenario.request.state}. I've recorded your "
                "research context and will keep every site choice and priority decision with you."
            )))
        return results

    def respond(self, message: str, scenario: Scenario, results: Iterable[AgentResult]) -> str:
        """Produce the sole user-facing reply from Gemini, with a safe fallback.

        Specialists are deliberately supplied as private context: their status
        strings are not the terminal's conversational interface.
        """

        result_list = list(results)
        context = "\n".join(
            f"- {result.summary}" + (f" Blockers: {' '.join(result.blockers)}" if result.blockers else "")
            for result in result_list
        )
        if self.llm is not None:
            prompt = (
                "You are the Vaxim master agent and the only user-facing voice. Reply helpfully and naturally "
                "to every user message, including casual or unclear messages. Internal specialist notes are private "
                "context, not text to repeat verbatim. Be concise. State what was actually done, what has not been "
                "started, and the next user-controlled action when relevant. Never select a placement candidate, change "
                "priorities, invent inputs, claim research/jobs/simulations ran when they did not, or expose raw errors. "
                "A county and state are sufficient for Vaxim: never ask for a ZIP code or city when a county is supplied. "
                "Treat validation notes as hard facts. If the disease has no preventive vaccine, clearly say that a vaccination "
                "deployment plan cannot be created; do not suggest one.\n\n"
                f"User message: {message}\n"
                f"Scenario: outbreak={scenario.request.outbreak!r}; city={scenario.request.city!r}; "
                f"state={scenario.request.state!r}; selected_candidate={scenario.selected_candidate_id!r}.\n"
                f"Internal specialist notes:\n{context}"
            )
            try:
                self._status("Calling AI model")
                with redirect_stderr(io.StringIO()):
                    response = self.llm.text(prompt).strip()
                if response:
                    scenario.append_history("master", response)
                    return response
            except Exception:
                # Natural-language conversation remains available when both
                # configured providers are unavailable.
                pass
        fallback = self._fallback_response(message, scenario, result_list)
        scenario.append_history("master", fallback)
        return fallback

    def population_plan_handoff(self, scenario: Scenario, *, outputs: str) -> str:
        """Ask for the small amount of user-owned optimizer intent after a build.

        This is deliberately separate from the ordinary job-completion prose:
        a synthetic population makes placement analysis possible, but it does
        not create a plan, select sites, or require the user to select one.
        """

        fallback = (
            f"The synthetic population for {scenario.request.city}, {scenario.request.state} is ready, and its "
            "interactive map has opened. Before I run the placement optimizer and open the plan-triangle map, "
            "reply in one message with:\n\n"
            "1. The number of mobile vaccination locations/vans to examine (for example, compare 1–6, or use 4).\n"
            "2. Whether you want the optimizer to consider all eligible locations or keep any depots/sites you name fixed.\n"
            "3. Your main emphasis: broad coverage, underserved/MUA-P access, or using fewer resources.\n\n"
            "You can also simply say, “Help me create a vaccination plan,” and I’ll guide this short setup without "
            "choosing sites or priorities for you."
        )
        if self.llm is not None:
            prompt = (
                "You are the Vaxim master agent. A synthetic-population job has just completed. Write a concise, "
                "warm next-step handoff. Confirm that the population and interactive map are ready, then ask no more "
                "than these three user-controlled planning inputs: (1) number of mobile locations/vans to examine "
                "(for example, compare 1–6, or use 4), (2) whether to "
                "keep user-named depots or sites fixed versus considering all eligible locations, and (3) the main "
                "emphasis—broad coverage, underserved/MUA-P access, or fewer resources. Say that after the user replies, "
                "Vaxim will run the optimizer and open the plan-triangle map. Do not ask about a vaccine candidate, do not "
                "ask the user to select anything, do not make choices, and do not claim that optimization has started. "
                "A county alone is sufficient; never request a city, ZIP code, or disease.\n\n"
                f"Scenario: county={scenario.request.city!r}; state={scenario.request.state!r}.\n"
                f"Completed outputs: {outputs}"
            )
            try:
                self._status("Calling AI model")
                with redirect_stderr(io.StringIO()):
                    response = self.llm.text(prompt).strip()
                # Keep the public contract deterministic if a provider ignores
                # the non-negotiable user-control rules in the prompt.
                prohibited = ("candidate", "select a", "choose a")
                if response and not any(term in response.casefold() for term in prohibited):
                    scenario.append_history("master", response)
                    return response
            except Exception:
                pass
        scenario.append_history("master", fallback)
        return fallback

    @staticmethod
    def _fallback_response(message: str, scenario: Scenario, results: list[AgentResult]) -> str:
        completed = next((result for result in results if result.summary.startswith("Managed job completed:")), None)
        if completed:
            summary = completed.summary.replace(" Summarize what is complete and state the next user-controlled Vaxim step.", "")
            if "plan triangle map" in summary.casefold():
                return summary + " Use the map to explore the coverage, MUA/P-access, and resource trade-offs."
            return summary + " Next, inspect the population map and ask for mobility preparation or optimization when you are ready."
        route_started = next((result for result in results if result.summary.startswith("Selected ") and "started its routing plan" in result.summary), None)
        if route_started:
            return route_started.summary
        validation = next((result for result in results if result.artifact_ids and any(
            scenario.artifacts.get(artifact_id) and scenario.artifacts[artifact_id].kind == "study_validation"
            for artifact_id in result.artifact_ids
        )), None)
        if validation and validation.blockers:
            return validation.summary + " " + " ".join(validation.blockers)
        if validation:
            return validation.summary + " You can now ask a specific research question or request candidate-plan preparation."
        if any("will not choose" in result.summary for result in results):
            return (
                "I can help you compare the available plans, but I will not choose one for you. "
                "Use /show candidates to inspect the trade-offs, then /select <candidate-id> when you want "
                "to make the placement decision."
            )
        if any("Research request recorded" in result.summary for result in results):
            return (
                f"Thanks - I can help with a {scenario.request.outbreak} vaccination plan for "
                f"{scenario.request.city}, {scenario.request.state}. I've recorded your research context. "
                "The next planning step is preparing population and mobility inputs; once you explicitly request "
                "that, I will generate candidate plans for you to inspect and select."
            )
        if scenario.request.outbreak and scenario.request.city and scenario.request.state:
            return (
                f"I have your active {scenario.request.outbreak} scenario for {scenario.request.city}, "
                f"{scenario.request.state}. What would you like to explore next?"
            )
        return (
            "I'm here to help with your Vaxim scenario. Tell me what you want to explore - research, data preparation, "
            "candidate plans, routing, or simulated uptake - and I will use the relevant internal tools without making "
            "decisions for you."
        )

    @staticmethod
    def compose(results: Iterable[AgentResult]) -> str:
        """Combine internal outputs neutrally without selecting a plan."""

        blocks = []
        for result in results:
            block = result.summary
            if result.blockers:
                block += "\nBlocked: " + " ".join(result.blockers)
            if result.job_ids:
                block += "\nJobs: " + ", ".join(result.job_ids)
            blocks.append(block)
        return "\n\n".join(blocks)


_STATE_NAMES = {
    "alabama": "AL", "alaska": "AK", "arizona": "AZ", "arkansas": "AR", "california": "CA", "colorado": "CO",
    "connecticut": "CT", "delaware": "DE", "florida": "FL", "georgia": "GA", "hawaii": "HI", "idaho": "ID",
    "illinois": "IL", "indiana": "IN", "iowa": "IA", "kansas": "KS", "kentucky": "KY", "louisiana": "LA",
    "maine": "ME", "maryland": "MD", "massachusetts": "MA", "michigan": "MI", "minnesota": "MN", "mississippi": "MS",
    "missouri": "MO", "montana": "MT", "nebraska": "NE", "nevada": "NV", "new hampshire": "NH", "new jersey": "NJ",
    "new mexico": "NM", "new york": "NY", "north carolina": "NC", "north dakota": "ND", "ohio": "OH", "oklahoma": "OK",
    "oregon": "OR", "pennsylvania": "PA", "rhode island": "RI", "south carolina": "SC", "south dakota": "SD", "tennessee": "TN",
    "texas": "TX", "utah": "UT", "vermont": "VT", "virginia": "VA", "washington": "WA", "west virginia": "WV",
    "wisconsin": "WI", "wyoming": "WY",
}


def _normalize_state(value: str | None) -> str | None:
    """Accept a postal code, full state name, or close misspelling—never junk."""

    text = (value or "").strip().casefold()
    if not text:
        return None
    if text in _STATE_NAMES:
        return _STATE_NAMES[text]
    if len(text) == 2 and text.upper() in set(_STATE_NAMES.values()):
        return text.upper()
    match = difflib.get_close_matches(text, _STATE_NAMES, n=1, cutoff=.82)
    return _STATE_NAMES[match[0]] if match else None


def _normalize_city(value: str | None) -> str | None:
    text = (value or "").strip(" ,.")
    return text.title() if text else None


def _fallback_intake(message: str) -> IntakeFacts:
    """Small offline intake parser used only when a model provider is unavailable."""

    text = message.strip()
    # County is Vaxim's supported planning geography. Accept the common
    # conversational form "on Hinds County MS" without requiring a city,
    # ZIP code, commas, or the word "in".
    # A county/state pair is complete location information even when it is
    # stated as a fragment ("right now. Hinds County misipispi") rather than
    # following a preposition.  The former expression only accepted "in/on/
    # for Hinds County ...", letting the conversational layer acknowledge a
    # place which was never written into the scenario state.
    county_pairs = list(re.finditer(r"(?=\b([A-Za-z]+(?:\s+[A-Za-z]+){0,2}\s+County)\s*,?\s+([A-Za-z]{2,})\b)", text, re.I))
    # The pattern can begin before the county name (for example, at
    # "synth pop on Hinds County"). Prefer the shortest complete county
    # phrase ending before the stated state token.
    county_pair = min(county_pairs, key=lambda item: len(item.group(1).split()), default=None)
    if county_pair:
        state = _normalize_state(county_pair.group(2))
        # The word immediately following an explicitly named county is a
        # tightly scoped state token, so tolerate a heavier typo here than in
        # free-form prose (e.g. "misipie" -> Mississippi).
        if state is None:
            close = difflib.get_close_matches(county_pair.group(2).casefold(), _STATE_NAMES, n=1, cutoff=.65)
            state = _STATE_NAMES[close[0]] if close else None
        disease_match = re.search(r"\b(measles|influenza|flu|covid(?:-19)?|mumps|pertussis|whooping cough|hepatitis [a-z]|hiv|human immunodeficiency virus)\b", text, re.I)
        return IntakeFacts(
            city=_normalize_city(county_pair.group(1)), state=state,
            outbreak=disease_match.group(1).casefold() if disease_match else None,
        )
    state, location = None, None
    for name, code in sorted(_STATE_NAMES.items(), key=lambda item: len(item[0]), reverse=True):
        match = re.search(rf"\b{re.escape(name)}\b", text, re.I)
        if match:
            state = code
            before = text[:match.start()].rstrip(" ,")
            location_match = re.search(r"\bin\s+(.+)$", before, re.I)
            location = location_match.group(1).strip(" ,") if location_match else None
            break
    if state is None:
        # Keep a misspelled state from preventing a user-authored investigation
        # from being initialized.  Only compare individual state-name tokens;
        # city/county names are never fuzzily altered.
        for token_match in re.finditer(r"[A-Za-z]+", text):
            match = difflib.get_close_matches(token_match.group(0).casefold(), _STATE_NAMES, n=1, cutoff=.82)
            if match:
                name, state = match[0], _STATE_NAMES[match[0]]
                before = text[:token_match.start()].rstrip(" ,.")
                location_match = re.search(r"\bin\s+(.+)$", before, re.I)
                location = location_match.group(1).strip(" ,.") if location_match else None
                break
    if state is None:
        match = re.search(r"\b([A-Z]{2})\b\s*$", text)
        if match:
            state = match.group(1)
            before = text[:match.start()].rstrip(" ,")
            location_match = re.search(r"\bin\s+(.+)$", before, re.I)
            location = location_match.group(1).strip(" ,") if location_match else None
    # Diseases are intentionally kept to simple named public-health terms; an
    # unrecognized phrase stays absent instead of being invented.
    disease_match = re.search(r"\b(measles|influenza|flu|covid(?:-19)?|mumps|pertussis|whooping cough|hepatitis [a-z]|hiv|human immunodeficiency virus)\b", text, re.I)
    return IntakeFacts(city=location.title() if location else None, state=state, outbreak=disease_match.group(1).casefold() if disease_match else None)
