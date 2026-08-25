"""Input adaptation, output generation, and command line for the need-based ABM."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import yaml

from .model import Agent, Building, Leg, NeedScheduler, _haversine_km, _role, assign_candidates, write_legs, write_trip_chains
from .sampling import representative_agent_ids

DEFAULT_CONFIG = Path(__file__).with_name("config") / "need_mobility.yaml"


def _progress(label: str, current: int, total: int) -> None:
    """Render a compact terminal progress bar without an extra dependency."""
    total = max(1, total)
    if current != total and current % max(1, total // 100) != 0:
        return
    width, fraction = 28, min(1.0, current / total)
    bar = "#" * round(width * fraction) + "-" * (width - round(width * fraction))
    print(f"\r{label}: [{bar}] {current:,}/{total:,} ({fraction:.0%})", end="\n" if current >= total else "", flush=True)


def load_config(path: str | Path | None = None) -> dict:
    """Load an editable YAML scenario config."""
    with Path(path or DEFAULT_CONFIG).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("ABM config must be a YAML mapping")
    return config


def _number(value: object) -> float | None:
    try:
        number = float(str(value).strip())
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _truth(value: object) -> int:
    return int(str(value or "").strip().casefold() in {"1", "true", "yes"})


def _read_pois(path: str | Path) -> dict[str, list[Building]]:
    categories: dict[str, list[Building]] = defaultdict(list)
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            longitude, latitude, category = _number(row.get("longitude")), _number(row.get("latitude")), row.get("category", "")
            if longitude is not None and latitude is not None and category:
                categories[category].append(Building(row["poi_id"], category, longitude, latitude))
    missing = [category for category in ("restaurants", "recreation", "errands") if not categories[category]]
    if missing:
        raise ValueError("POI catalog lacks required categories: " + ", ".join(missing))
    return categories


def _choose_anchor(home: Building, candidates: list[Building], seed: int, agent_id: int) -> str | None:
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda item: _haversine_km(home, item))[: min(20, len(candidates))]
    weights = [1 / (index + 1) for index in range(len(ranked))]
    return random.Random(seed + agent_id * 101).choices(ranked, weights=weights, k=1)[0].id


def read_agents(population_path: str | Path, poi_path: str | Path, config: dict, population_limit: int | None = None) -> tuple[list[Agent], dict[str, Building]]:
    """Adapt a Vaxim synthetic population and mobility POI catalog into ABM state."""
    print("Loading Vaxim population and OSM activity locations...", flush=True)
    poi_categories = _read_pois(poi_path)
    buildings = {building.id: building for values in poi_categories.values() for building in values}
    agents: list[Agent] = []
    with Path(population_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if population_limit is not None and len(agents) >= population_limit:
                break
            longitude, latitude = _number(row.get("home_longitude")), _number(row.get("home_latitude"))
            if longitude is None or latitude is None:
                continue
            try:
                agent_id = int(row["agent_id"])
            except (KeyError, ValueError) as exc:
                raise ValueError("Population CSV requires integer agent_id values") from exc
            home_id = f"home:{row.get('home_id') or agent_id}"
            home = Building(home_id, "home", longitude, latitude)
            buildings[home_id] = home
            role = _role(row.get("role", ""))
            work = _choose_anchor(home, poi_categories.get("workplace", []), int(config["seed"]), agent_id) if role in {"worker", "student_worker"} else None
            school = _choose_anchor(home, poi_categories.get("schools", []), int(config["seed"]) + 1, agent_id) if role in {"student", "student_worker"} else None
            age = (row.get("age_group") or "").strip()
            mortality = float(config["mortality_probabilities"].get(age, 0.0))
            agents.append(Agent(agent_id, role, home_id, work, school, _truth(row.get("vaccinated")), mortality_probability=mortality, attributes=dict(row)))
    if not agents:
        raise ValueError("Population CSV contains no agents with valid home coordinates")
    print(f"Loaded {len(agents):,} agents; assigning stable candidate destinations...", flush=True)
    for index, agent in enumerate(agents, 1):
        assign_candidates(agent, buildings, config, int(config["seed"]))
        _progress("Candidate destinations", index, len(agents))
    return agents, buildings


def write_ticks(path: str | Path, agents: list[Agent], legs: list[Leg], buildings: dict[str, Building], days: int, config: dict, *, trace_agent_ids: set[str] | None = None, seird_path: str | Path | None = None) -> None:
    """Replay legs at fixed ticks and simulate ASSIP-style co-location disease transmission."""
    tick_minutes, rng = int(config["tick_minutes"]), random.Random(int(config["seed"]))
    total_ticks = days * 1440 // tick_minutes
    print(f"Replaying mobility and disease transmission across {total_ticks:,} ticks...", flush=True)
    order = {agent.id: index for index, agent in enumerate(agents)}
    events: dict[int, list[Leg]] = defaultdict(list)
    for leg in legs:
        events[math.ceil(leg.arrive_absolute_minute / tick_minutes) * tick_minutes].append(leg)
    states = {agent.id: "Susceptible" for agent in agents}; ends: dict[int, float | None] = dict.fromkeys(states)
    infected, previous = dict.fromkeys(states, 0), dict.fromkeys(states, False)
    state_counts = {"Susceptible": len(agents), "Exposed": 0, "Infectious": 0, "Recovered": 0, "Dead": 0}
    by_id, current = {agent.id: agent for agent in agents}, {agent.id: (agent.home_id, "home") for agent in agents}
    occupants: dict[str, set[int]] = defaultdict(set)
    for agent in agents: occupants[agent.home_id].add(agent.id)
    for agent in rng.sample(agents, min(round(len(agents) * float(config["infectious_start_rate"])), len(agents))):
        states[agent.id], previous[agent.id], ends[agent.id] = "Infectious", True, rng.uniform(*config["infection_duration_days"]) * 1440
        state_counts["Susceptible"] -= 1; state_counts["Infectious"] += 1
    progress: dict[int, list[int]] = defaultdict(list)
    def schedule(agent_id: int) -> None:
        if ends[agent_id] is not None: progress[math.ceil(ends[agent_id] / tick_minutes) * tick_minutes].append(agent_id)
    for agent_id in states:
        if states[agent_id] == "Infectious": schedule(agent_id)
    fields = ["tick", "agent_id", "disease_state", "lat", "lon", "n_infected", "agents_contacted", "needs", "location_category"]
    trace_ids = None if trace_agent_ids is None else {str(agent_id) for agent_id in trace_agent_ids}
    if trace_ids is None:
        print("Writing detailed tick traces for every simulated agent...", flush=True)
    else:
        print(f"Writing detailed tick traces for {len(trace_ids):,} representative agents; full-population SEIRD counts remain enabled...", flush=True)
    with Path(path).open("w", newline="", encoding="utf-8") as handle, (Path(seird_path).open("w", newline="", encoding="utf-8") if seird_path is not None else _NullWriter()) as seird_handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        seird_writer = csv.DictWriter(seird_handle, fieldnames=["tick", "minute", "susceptible", "exposed", "infectious", "recovered", "dead"])
        if seird_path is not None:
            seird_writer.writeheader()
        for tick_number, absolute in enumerate(range(0, days * 1440, tick_minutes), 1):
            for agent_id in sorted(progress.pop(absolute, []), key=order.__getitem__):
                if states[agent_id] == "Exposed":
                    state_counts["Exposed"] -= 1; state_counts["Infectious"] += 1
                    states[agent_id], ends[agent_id] = "Infectious", absolute + rng.uniform(*config["infection_duration_days"]) * 1440; schedule(agent_id)
                elif states[agent_id] == "Infectious":
                    if rng.random() < by_id[agent_id].mortality_probability:
                        location = current.pop(agent_id)[0]; occupants[location].remove(agent_id); states[agent_id], ends[agent_id] = "Dead", None
                        state_counts["Infectious"] -= 1; state_counts["Dead"] += 1
                    else:
                        states[agent_id], ends[agent_id] = "Recovered", absolute + rng.uniform(*config["immunity_duration_days"]) * 1440; schedule(agent_id)
                        state_counts["Infectious"] -= 1; state_counts["Recovered"] += 1
                else:
                    states[agent_id], ends[agent_id] = "Susceptible", None
                    state_counts["Recovered"] -= 1; state_counts["Susceptible"] += 1
            for leg in events.pop(absolute, []):
                if states[leg.agent_id] != "Dead":
                    old = current[leg.agent_id][0]; occupants[old].remove(leg.agent_id); occupants[leg.destination_id].add(leg.agent_id); current[leg.agent_id] = (leg.destination_id, leg.destination_kind)
            contacts: dict[int, list[int]] = defaultdict(list); exposures: list[tuple[int, int]] = []
            for agent_id in sorted((item for item, state in states.items() if state == "Infectious"), key=order.__getitem__):
                people = sorted(occupants[current[agent_id][0]] - {agent_id}, key=order.__getitem__)
                for other_id in rng.sample(people, min(int(math.log2(len(people) + 1)), len(people))):
                    contacts[agent_id].append(other_id); contacts[other_id].append(agent_id)
                    if states[other_id] == "Susceptible":
                        key = ("reinfection_chance_with_vaccine" if by_id[other_id].vaccinated else "reinfection_chance") if previous[other_id] else ("infection_chance_with_vaccine" if by_id[other_id].vaccinated else "infection_chance")
                        if rng.random() < float(config[key]): exposures.append((agent_id, other_id))
            for source, target in exposures:
                if states[target] == "Susceptible":
                    states[target], previous[target], ends[target] = "Exposed", True, absolute + rng.uniform(*config["exposed_duration_days"]) * 1440; infected[source] += 1; schedule(target)
                    state_counts["Susceptible"] -= 1; state_counts["Exposed"] += 1
            if seird_path is not None:
                seird_writer.writerow({"tick": absolute // tick_minutes, "minute": absolute, **{key.casefold(): value for key, value in state_counts.items()}})
            for agent in agents:
                if states[agent.id] == "Dead" or (trace_ids is not None and str(agent.id) not in trace_ids): continue
                location, activity = current[agent.id]; building = buildings[location]
                writer.writerow({"tick": absolute // tick_minutes, "agent_id": agent.id, "disease_state": states[agent.id], "lat": f"{building.latitude:.8f}", "lon": f"{building.longitude:.8f}", "n_infected": infected[agent.id], "agents_contacted": json.dumps(sorted(set(contacts[agent.id]))), "needs": json.dumps({key: round(value, 4) for key, value in agent.needs.items()}, sort_keys=True), "location_category": activity})
            _progress("Disease ticks", tick_number, total_ticks)


class _NullWriter:
    """Context manager used when aggregate SEIRD output is not requested."""
    def write(self, _value: str) -> int: return 0
    def __enter__(self): return self
    def __exit__(self, *_args): return False


def run_simulation(population_path: str | Path, poi_path: str | Path, output_dir: str | Path, *, config_path: str | Path | None = None, days: int | None = None, population_limit: int | None = None, trace_agent_count: int | None = 1_000, seed: int | None = None) -> dict[str, Path]:
    """Run the independent need-based ABM and return its output paths."""
    config = load_config(config_path)
    if days is not None: config["simulation_days"] = days
    if seed is not None: config["seed"] = seed
    print("Starting Vaxim need-based ABM...", flush=True)
    agents, buildings = read_agents(population_path, poi_path, config, population_limit)
    scheduler, legs = NeedScheduler(buildings, config, int(config["seed"])), []
    total_days = int(config["simulation_days"])
    print(f"Building need-driven schedules for {len(agents):,} agents over {total_days:,} days...", flush=True)
    for day in range(total_days):
        for agent in agents:
            legs.extend(scheduler.build_day(agent, day))
        _progress("Daily schedules", day + 1, total_days)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    paths = {"legs": output / "need_trip_legs.csv", "chains": output / "need_trip_chains.csv", "ticks": output / "need_agent_ticks.csv", "seird": output / "need_seird_counts.csv"}
    print(f"Writing {len(legs):,} trip legs and daily chains...", flush=True)
    write_legs(paths["legs"], legs); write_trip_chains(paths["chains"], agents, legs, total_days)
    simulated_ids = {str(agent.id) for agent in agents}
    trace_ids = None if trace_agent_count in {None, 0} else representative_agent_ids(population_path, trace_agent_count, int(config["seed"])) & simulated_ids
    if trace_ids is not None:
        target = min(trace_agent_count, len(agents))
        # A caller may combine a full-population source CSV with a temporary
        # population cap. Preserve the available stratified IDs and fill any
        # gap deterministically from the simulated subset rather than failing.
        if len(trace_ids) < target:
            available = sorted(simulated_ids - trace_ids, key=int)
            trace_ids.update(random.Random(int(config["seed"])).sample(available, target - len(trace_ids)))
    write_ticks(paths["ticks"], agents, legs, buildings, total_days, config, trace_agent_ids=trace_ids, seird_path=paths["seird"])
    print("ABM run complete.", flush=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Vaxim's ASSIP-style need-based ABM.")
    parser.add_argument("population", help="Vaxim synthetic population CSV")
    parser.add_argument("pois", help="Vaxim mobility POI catalog CSV")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--config", help="Editable YAML scenario configuration")
    parser.add_argument("--days", type=int); parser.add_argument("--population-limit", type=int); parser.add_argument("--trace-agent-count", type=int, default=1_000, help="Representative agents with detailed ticks; use 0 for all agents"); parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    paths = run_simulation(args.population, args.pois, args.output, config_path=args.config, days=args.days, population_limit=args.population_limit, trace_agent_count=args.trace_agent_count, seed=args.seed)
    for name, path in paths.items(): print(f"{name}: {path}")


if __name__ == "__main__": main()
