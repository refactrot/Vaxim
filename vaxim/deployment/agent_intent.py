"""User intent parsing, authorization, and scenario request construction."""
from __future__ import annotations
import difflib
import re
from pathlib import Path
from .operations import TriangleRequest
from .scenario import Scenario
from .agent_contracts import SpecialistTask, IntakeFacts, TurnIntent

_SPECIALIST_PATTERNS = {
    "research": r"\b(research|investigat\w*|evidence|outbreak|source|citation)\b",
    "data": r"\b(population|mobility|poi|download|data|county|vax|vaccin\w*)\b",
    "optimize": r"\b(optimi[sz]\w*|triangle|frontier|pareto|mua|vax|vaccin\w*|placement plan|coverage|eligible locations|depots?)\b",
    "route": r"\b(routes?|routing|schedule|van trip|road routes?)\b",
    "abm": r"\b(abm|simulat\w*|uptake|capacity|queue|attendance|unmet demand)\b",
    "results": r"\b(show|status|artifact|result|compare|selected|which sites?|rank)\b",
}

def _specialist_is_explicit(name: str, message: str) -> bool:
    pattern = _SPECIALIST_PATTERNS.get(name)
    return bool(pattern and re.search(pattern, message, re.I))

_MODEL_ACTIONS_BY_SPECIALIST = {
    "research": frozenset({"research"}),
    "data": frozenset({"prepare_population", "prepare_mobility"}),
    "optimize": frozenset({"optimize", "import_frontier"}),
    "route": frozenset({"select_candidate", "route"}),
    "abm": frozenset({"train_behavior", "link_abm", "simulate_uptake", "compare_infection"}),
    "results": frozenset({"inspect"}),
}

def _model_action_is_allowed(specialist: str, action: str) -> bool:
    """Validate the LLM's schema action against that specialist's catalog."""

    return action in _MODEL_ACTIONS_BY_SPECIALIST.get(specialist, frozenset())

def _offline_work_is_negated(message: str) -> bool:
    """Conservatively leave writes unstarted when offline wording forbids work."""

    return bool(re.search(r"\b(?:do not|don['’]?t|never)\b", message, re.I))


def _action_is_explicit(action: str, message: str, scenario: Scenario) -> bool:
    if action != "inspect" and _offline_work_is_negated(message):
        return False
    text = message.casefold()
    patterns = {
        "research": r"\b(research|investigate|find evidence|look up|search for|source)\b",
        "prepare_population": r"\b(get|generate|build|create|make|produce|regenerate|rebuild|rerun|run)\b.{0,50}\b(population|synth(?:etic)?\s*pop|(?:vax|vaccination)\s+plan)\b",
        "prepare_mobility": r"\b(get|generate|build|create|prepare|rerun|run)\b.{0,50}\b(mobility|trip chains?)\b",
        "optimize": r"\b(optimi[sz]\w*|run (?:the )?optimizer|placement plan|plan triangle)\b",
        "import_frontier": r"\b(?:import\s+)?(?:frontier|triangle)\s+[^\s]+\.csv\b",
        "select_candidate": r"\b(?:select|choose|use|want|like|routes?|routing|schedule)\b.{0,40}\btriangle[\s_-]*\d{1,2}\b|\btriangle[\s_-]*\d{1,2}\b.{0,40}\b(?:select|choose|use|want|like|routes?|routing|schedule)\b",
        "route": r"\b(routes?|routing|schedule|road routes?|routing plan)\b",
        "train_behavior": r"\b(train|fit)\b.{0,40}\b(behavior|abm|uptake)\b",
        "link_abm": r"\blink\b.{0,20}\babm\b",
        "simulate_uptake": r"\bsimulat(?:e|ion)\b|\b(?:run|start|regenerate|rerun)\b.{0,50}\b(?:abm|uptake(?:\s+simulation)?|site[- ]level uptake)\b|\blink the abm and run\b",
        "inspect": r"\b(show|status|inspect|list|what (?:is|are)|which|compare|rank|demographic|access patterns)\b",
    }
    if action in patterns and re.search(patterns[action], text, re.I):
        return True
    if action == "optimize" and _looks_like_planning_answer(message):
        return True
    if action == "route" and scenario.selected_candidate_id and re.search(r"\b(?:yes|confirm)\b.{0,50}\bdefault data\b", text):
        return True
    return False

def _looks_like_planning_answer(message: str) -> bool:
    text = message.casefold()
    has_fleet = bool(re.search(
        r"\b(?:\d{1,2}\s*(?:-|–|to|through)\s*\d{1,2}|\d{1,2}\s*(?:mobile\s+)?(?:locations?|vans?))\b",
        text,
    ))
    has_sites = bool(re.search(r"\b(all eligible|all locations|flexible sites?|depots?)\b", text))
    has_emphasis = bool(re.search(r"\b(mua(?:[-/ ]?p)?|underserved|deserts?|coverage|resources?|smallest fleet)\b", text))
    return has_fleet and has_sites and has_emphasis

def _fallback_tasks(message: str, scenario: Scenario) -> list[SpecialistTask]:
    tasks: list[SpecialistTask] = []
    by_specialist = {
        "research": ["research"],
        "data": ["prepare_population", "prepare_mobility"],
        "optimize": ["optimize", "import_frontier"],
        "route": ["select_candidate", "route"],
        "abm": ["train_behavior", "link_abm", "simulate_uptake"],
        "results": ["inspect"],
    }
    for specialist, actions in by_specialist.items():
        explicit = [action for action in actions if _action_is_explicit(action, message, scenario)]
        if explicit or _specialist_is_explicit(specialist, message):
            tasks.append(SpecialistTask(specialist=specialist, intent=message, actions=explicit))

    # A first, clearly stated study location plus vaccination-plan intent is
    # the documented convenience authorization for the default population flow.
    facts = _fallback_intake(message)
    if not _offline_work_is_negated(message) and facts.city and facts.state and re.search(r"\b(?:vax|vaccination)\s+plan\b|\b(?:synthetic\s+)?population\b", message, re.I):
        data = next((task for task in tasks if task.specialist == "data"), None)
        if data is None:
            tasks.append(SpecialistTask(specialist="data", intent=message, actions=["prepare_population"]))
        elif "prepare_population" not in data.actions:
            data.actions.append("prepare_population")
    return tasks

def _action_dependencies(actions: set[str], candidate_id: str | None = None) -> set[str]:
    """Complete tool prerequisites for already-authorized semantic actions."""

    actions = set(actions)
    if "route" in actions and candidate_id is not None:
        actions.add("select_candidate")
    if actions & {"simulate_uptake", "compare_infection"}:
        actions.add("link_abm")
    return actions


def _authorized_actions(intent: TurnIntent, message: str, scenario: Scenario) -> set[str]:
    if intent.model_parsed and intent.turn_kind == "conversation":
        return set()
    if intent.model_parsed:
        # The schema-constrained model declares the work and the specialists.
        # Runtime guards still enforce each catalog and prerequisite.
        actions = {
            action for task in intent.tasks for action in task.actions
            if _model_action_is_allowed(task.specialist, action)
        }
        if intent.routing_requested:
            actions.add("route")
    else:
        actions = {
            action for task in intent.tasks for action in task.actions
            if _action_is_explicit(action, message, scenario)
        }
        actions.update(action for task in _fallback_tasks(message, scenario) for action in task.actions)
    # Selecting the model's user-chosen candidate and linking an existing
    # behavior model are prerequisites, not additional permission questions.
    # No message keyword can add to a successful model decision, even when
    # the provider uses the legacy auto classification.
    return _action_dependencies(actions, intent.route_candidate_id)

def _population_path(scenario: Scenario) -> str | None:
    return next((
        artifact.paths.get("csv") for artifact in reversed(list(scenario.artifacts.values()))
        if artifact.kind == "synthetic_population" and artifact.paths.get("csv")
        and Path(artifact.paths["csv"]).is_file()
    ), None)

def _recorded_artifact_facts(scenario: Scenario) -> str:
    """Format scenario artifacts as non-negotiable context for the responder."""

    facts: list[str] = []
    latest_result = {}
    for artifact in scenario.artifacts.values():
        if artifact.kind in {"infection_comparison", "uptake_simulation"}:
            latest_result[(artifact.kind, artifact.summary.get("candidate_id"))] = artifact.id
    for artifact in scenario.artifacts.values():
        summary = {key: value for key, value in artifact.summary.items() if key != "demo_cache_key"}
        key = (artifact.kind, summary.get("candidate_id"))
        if key in latest_result and latest_result[key] != artifact.id:
            # Keep the historical artifact address, but do not duplicate large
            # numerical summaries or let an old run masquerade as current.
            summary = {"candidate_id": summary.get("candidate_id"), "earlier_result": True}
        from .demo_cache import enabled
        paths = "" if enabled() else ", ".join(
            f"{name}={path}" for name, path in sorted(artifact.paths.items()) if path
        )
        facts.append(f"- {artifact.kind}" + (f": {paths}" if paths else "") + f"; evidence={summary}")
    return "\n".join(facts) if facts else "- None recorded."

def _scenario_chat_history(scenario: Scenario) -> str:
    """Return the complete persisted conversation for response continuity."""

    history = [
        f"[{item.get('role', 'unknown')}] {item.get('text', '')}"
        for item in scenario.history
    ]
    return "\n".join(history) if history else "- No earlier messages."

def _triangle_request_for(scenario: Scenario) -> TriangleRequest | None:
    """Build an optimizer request from model-extracted scenario choices."""

    population = _population_path(scenario)
    if not population or not scenario.request.city or not scenario.request.state:
        return None
    mobility = next((artifact for artifact in reversed(list(scenario.artifacts.values()))
                     if artifact.kind == "weekly_mobility" and artifact.paths.get("legs") and artifact.paths.get("poi_csv")), None)
    output_dir = Path(population).parent / "deployment" / "split_triangle"
    return TriangleRequest(
        county=scenario.request.city, state=scenario.request.state,
        trip_legs_csv=mobility.paths["legs"] if mobility else "",
        poi_csv=mobility.paths["poi_csv"] if mobility else "",
        population_csv=population,
        output_dir=str(Path(mobility.paths["legs"]).parent / "split_triangle") if mobility else str(output_dir),
        k_min=scenario.request.minimum_mobile_units,
        k_max=scenario.request.mobile_units or 6,
        recommended_profile_id={"coverage": "triangle_01", "mua": "triangle_07", "resources": "triangle_10"}.get(scenario.request.planning_emphasis or ""),
        depot_policy=scenario.request.site_flexibility or "all_eligible",
    )

def _routing_candidate(message: str, scenario: Scenario) -> str | None:
    match = re.search(r"\btriangle[\s_-]*(\d{1,2})\b", message, re.I)
    if match:
        candidate = f"triangle_{int(match.group(1)):02d}"
        if candidate in scenario.candidates and _action_is_explicit("select_candidate", message, scenario):
            return candidate
    if scenario.selected_candidate_id and re.search(r"\b(?:yes|confirm)\b.{0,50}\bdefault data\b", message, re.I):
        return scenario.selected_candidate_id
    return scenario.selected_candidate_id

def _route_van_count(message: str, task: SpecialistTask | None = None) -> int | None:
    match = re.search(r"\b(\d{1,2})\s*(?:mobile\s+)?vans?\b", message, re.I)
    if match:
        return int(match.group(1))
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
             "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    match = re.search(r"\b(" + "|".join(words) + r")\s+(?:mobile\s+)?vans?\b", message, re.I)
    return words[match.group(1).casefold()] if match else None

def _find_behavior_model(scenario: Scenario) -> Path | None:
    for artifact in reversed(list(scenario.artifacts.values())):
        if artifact.kind == "vaccination_behavior_model" and artifact.paths.get("model"):
            path = Path(artifact.paths["model"])
            if path.is_file():
                return path
    population = _population_path(scenario)
    if population:
        county = (scenario.request.city or "").replace(" ", "_").casefold()
        state = (scenario.request.state or "").casefold()
        candidates = list(Path("training/artifacts").glob(f"*{county}*{state}*/vaccination_behavior_model.json"))
        if candidates:
            return candidates[-1]
    return None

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
    text = re.sub(r"^(?:the\s+)?city\s+of\s+", "", text, flags=re.I)
    return text.title() if text else None

def _is_more_specific_county(candidate: str | None, value: str | None) -> bool:
    """Whether ``candidate`` restores only a dropped ``County`` suffix."""

    if not candidate or not value:
        return False
    county_match = re.fullmatch(r"(.+?)\s+County", candidate.strip(), re.I)
    return bool(county_match and county_match.group(1).casefold() == value.strip().casefold())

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
    county_pairs = list(re.finditer(
        r"(?=\b([\w]+(?:\s+[\w]+){0,2}\s+County)\s*,?\s+(?:(?:in|on|for)\s+)?((?!(?:in|on|for)\b)[A-Za-z]{2,})\b)",
        text,
        re.I,
    ))
    # The pattern can begin before the county name (for example, at
    # "synth pop on Hinds County"). Discard candidates that swallow a
    # location preposition, then keep the longest county name so a genuine
    # multi-word name such as "Doña Ana County" is not shortened to "Ana".
    county_names = [
        item for item in county_pairs
        if not re.search(r"\b(?:for|in|on|at|of|to|the)\b", item.group(1), re.I)
    ]
    county_pair = max(county_names, key=lambda item: len(item.group(1).split()), default=None)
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
    # A bare city followed by a postal abbreviation is common in plan
    # requests ("for Riverside, ca").  The older parser only accepted an
    # uppercase abbreviation at the very end and never captured the city.
    explicit_city = re.search(
        r"\b(?:the\s+)?city\s+of\s+([\w][\w .'-]*?)\s*,?\s+([A-Za-z]{2})\b(?=\s*(?:[.!?]|$))",
        text, re.I,
    )
    city_pair = explicit_city or re.search(
        r"\b(?:for|in|on|at)\s+([\w][\w .'-]*?)\s*,?\s+([A-Za-z]{2})\b(?=\s*(?:[.!?]|$))",
        text, re.I,
    )
    if city_pair:
        state = _normalize_state(city_pair.group(2))
        if state:
            disease_match = re.search(r"\b(measles|influenza|flu|covid(?:-19)?|mumps|pertussis|whooping cough|hepatitis [a-z]|hiv|human immunodeficiency virus)\b", text, re.I)
            return IntakeFacts(
                city=_normalize_city(city_pair.group(1)), state=state,
                outbreak=disease_match.group(1).casefold() if disease_match else None,
            )
    bare_pair = re.fullmatch(
        r"\s*((?:the\s+)?city\s+of\s+)?([\w]+(?:\s+[\w]+){0,3})\s*,\s*([A-Za-z]{2})\s*[.!?]?\s*",
        text, re.I,
    )
    if bare_pair and (state := _normalize_state(bare_pair.group(3))):
        return IntakeFacts(city=_normalize_city(bare_pair.group(2)), state=state)
    state, location = None, None
    for name, code in sorted(_STATE_NAMES.items(), key=lambda item: len(item[0]), reverse=True):
        match = re.search(rf"\b{re.escape(name)}\b", text, re.I)
        if match:
            state = code
            before = text[:match.start()].rstrip(" ,")
            location_match = re.search(r"\b(?:for|in|on|at|do)\s+(.+)$", before, re.I)
            location = location_match.group(1).strip(" ,") if location_match else None
            if location is None and re.fullmatch(r"(?:(?:the\s+)?city\s+of\s+)?[\w]+(?:\s+[\w]+){0,3}", before, re.I):
                location = before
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
    return IntakeFacts(city=_normalize_city(location), state=state, outbreak=disease_match.group(1).casefold() if disease_match else None)
