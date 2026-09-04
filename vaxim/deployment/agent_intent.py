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
    "abm": frozenset({"train_behavior", "link_abm", "simulate_uptake"}),
    "results": frozenset({"inspect"}),
}

def _model_action_is_allowed(specialist: str, action: str) -> bool:
    """Validate the LLM's schema action against that specialist's catalog."""

    return action in _MODEL_ACTIONS_BY_SPECIALIST.get(specialist, frozenset())

def _action_is_explicit(action: str, message: str, scenario: Scenario) -> bool:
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
        "simulate_uptake": r"\b(run|start|simulate|regenerate|rerun)\b.{0,50}\b(abm|uptake(?:\s+simulation)?|site[- ]level uptake)\b|\blink the abm and run\b",
        "inspect": r"\b(show|status|inspect|list|what (?:is|are)|which|compare|rank)\b",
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
    if facts.city and facts.state and re.search(r"\b(?:vax|vaccination)\s+plan\b|\b(?:synthetic\s+)?population\b", message, re.I):
        data = next((task for task in tasks if task.specialist == "data"), None)
        if data is None:
            tasks.append(SpecialistTask(specialist="data", intent=message, actions=["prepare_population"]))
        elif "prepare_population" not in data.actions:
            data.actions.append("prepare_population")
    return tasks

def _authorized_actions(intent: TurnIntent, message: str, scenario: Scenario) -> set[str]:
    if intent.model_parsed:
        # Schema-constrained LLM intent chooses the action.  The specialist
        # must still be relevant to the user's words, and the registry will
        # independently enforce its catalog and all runtime prerequisites.
        actions = {
            action for task in intent.tasks for action in task.actions
            if _specialist_is_explicit(task.specialist, message)
            and _model_action_is_allowed(task.specialist, action)
        }
    else:
        actions = {
            action for task in intent.tasks for action in task.actions
            if _action_is_explicit(action, message, scenario)
        }
        actions.update(action for task in _fallback_tasks(message, scenario) for action in task.actions)
    # The post-population handoff deliberately collects these three planning
    # choices as the user's authorization to run the optimizer.  Preserve that
    # authorization even when a structured model returns an otherwise-valid
    # intent without an ``optimize`` action.  Without this, the responder can
    # acknowledge all three choices but no managed job is actually submitted.
    if _looks_like_planning_answer(message):
        actions.add("optimize")
    # Explicit route and candidate language is operational authorization even
    # if a structured extractor omitted one part of a multi-stage request.
    if _action_is_explicit("route", message, scenario):
        actions.add("route")
    if _action_is_explicit("select_candidate", message, scenario):
        actions.add("select_candidate")
    # Reusing a saved behavior model to prepare a candidate-specific uptake
    # request is an implementation detail of an explicitly authorized
    # simulation, not a second user decision.  The ABM agent still fails if
    # no saved model is available; it simply must not ask to "link" one that
    # was already selected for the scenario.
    if "simulate_uptake" in actions:
        actions.add("link_abm")
    return actions

def _population_path(scenario: Scenario) -> str | None:
    return next((
        artifact.paths.get("csv") for artifact in reversed(list(scenario.artifacts.values()))
        if artifact.kind == "synthetic_population" and artifact.paths.get("csv")
        and Path(artifact.paths["csv"]).is_file()
    ), None)

def _recorded_artifact_facts(scenario: Scenario) -> str:
    """Format scenario artifacts as non-negotiable context for the responder."""

    facts: list[str] = []
    for artifact in scenario.artifacts.values():
        paths = ", ".join(
            f"{name}={path}" for name, path in sorted(artifact.paths.items()) if path
        )
        facts.append(f"- {artifact.kind}" + (f": {paths}" if paths else ""))
    return "\n".join(facts) if facts else "- None recorded."

def _scenario_chat_history(scenario: Scenario) -> str:
    """Return the complete persisted conversation for response continuity."""

    history = [
        f"[{item.get('role', 'unknown')}] {item.get('text', '')}"
        for item in scenario.history
    ]
    return "\n".join(history) if history else "- No earlier messages."

def _triangle_request_for(message: str, scenario: Scenario) -> TriangleRequest | None:
    if not re.search(r"\b(optimi[sz]\w*|run (?:the )?optimizer|placement plan|plan triangle)\b", message, re.I):
        return None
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
    )

def _planning_request_for(message: str, scenario: Scenario) -> TriangleRequest | None:
    population = _population_path(scenario)
    if not population or not scenario.request.city or not scenario.request.state:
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
    fixed = bool(re.search(r"\b(?:keep|fixed|default)\b.{0,40}\bdepots?\b|\bdepots?\b.{0,40}\b(?:fixed|default)\b", text))
    flexible = bool(re.search(r"\ball eligible|all locations|flexible sites?\b", text))
    if not (fixed or flexible):
        return None
    if re.search(r"\b(?:mua(?:[-/ ]?p)?|underserved|deserts?)\b", text):
        emphasis, profile = "mua", "triangle_07"
    elif re.search(r"\b(?:fewer resources|resources?|smallest fleet)\b", text):
        emphasis, profile = "resources", "triangle_10"
    elif re.search(r"\b(?:broad coverage|coverage)\b", text):
        emphasis, profile = "coverage", "triangle_01"
    else:
        return None
    policy = "fixed_default_depots" if fixed else "all_eligible"
    scenario.update_request(
        minimum_mobile_units=k_min, mobile_units=k_max, site_flexibility=policy, planning_emphasis=emphasis,
    )
    return TriangleRequest(
        county=scenario.request.city, state=scenario.request.state, trip_legs_csv="", poi_csv="",
        population_csv=population, output_dir=str(Path(population).parent / "deployment" / "split_triangle"),
        k_min=k_min, k_max=k_max, recommended_profile_id=profile, depot_policy=policy,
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
        r"(?=\b([A-Za-z]+(?:\s+[A-Za-z]+){0,2}\s+County)\s*,?\s+(?:(?:in|on|for)\s+)?((?!(?:in|on|for)\b)[A-Za-z]{2,})\b)",
        text,
        re.I,
    ))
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
