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
import numpy as np

from vaxim.progress import report_progress

from .model import Agent, Building, Leg, NeedScheduler, _haversine_km, _role, assign_candidates, write_legs, write_trip_chains
from .sampling import representative_agent_ids

DEFAULT_CONFIG = Path(__file__).with_name("config") / "need_mobility.yaml"
DEFAULT_NHTS_PERSONS = Path("data/web/nhts/2017/National_DC/perpub.csv")
DEFAULT_NHTS_TRIPS = Path("data/web/nhts/2017/National_DC/trippub.csv")


def _progress(label: str, current: int, total: int) -> None:
    """Render a compact terminal progress bar without an extra dependency."""
    total = max(1, total)
    if report_progress(label, current, total):
        return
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


def _population_geography(path: str | Path) -> tuple[str, str] | None:
    """Return the county/state embedded in a Vaxim population CSV."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle), None)
    if row and row.get("county", "").strip() and row.get("state", "").strip():
        return row["county"].strip(), row["state"].strip()
    return None


def _nhts_inputs() -> tuple[Path, Path]:
    """Return cached national NHTS tables, downloading them once if necessary."""
    if not (DEFAULT_NHTS_PERSONS.is_file() and DEFAULT_NHTS_TRIPS.is_file()):
        from vaxim.preprocessing.data_downloader import DatasetDownloader
        paths = DatasetDownloader("data").download_nhts_2017(county="National", state="DC")
        return paths["nhts_persons"], paths["nhts_trips"]
    return DEFAULT_NHTS_PERSONS, DEFAULT_NHTS_TRIPS


def _apply_cbsa_calibration(config: dict, population_path: str | Path, poi_path: str | Path, *, refresh: bool = False) -> str:
    """Load or fit a scheduler profile for this population's NHTS CBSA."""
    geography = _population_geography(population_path)
    if geography is None:
        cbsa = "XXXXX"
    else:
        from vaxim.mobility.cbsa import resolve_cbsa
        cbsa = resolve_cbsa(*geography, cache_dir="data")
    report_path = Path("output/calibration") / f"nhts_2017_cbsa_{cbsa}_need_scheduler.json"
    if refresh or not report_path.is_file():
        from .calibrate_nhts_2017 import calibrate
        persons, trips = _nhts_inputs()
        print(f"Calibrating need scheduler to 2017 NHTS CBSA {cbsa}; this is cached for later runs...", flush=True)
        report = calibrate(population=population_path, pois=poi_path, person_path=persons, trip_path=trips, output=report_path, cbsa=cbsa, population_limit=100, days=7)
    else:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        print(f"Using cached need-scheduler calibration for 2017 NHTS CBSA {cbsa}.", flush=True)
    config.update(report["best"]["parameters"])
    return cbsa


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


def read_agents(population_path: str | Path, poi_path: str | Path, config: dict, population_limit: int | None = None, agent_ids: set[str] | None = None) -> tuple[list[Agent], dict[str, Building]]:
    """Adapt a Vaxim synthetic population and mobility POI catalog into ABM state."""
    print("Loading Vaxim population and OSM activity locations...", flush=True)
    poi_categories = _read_pois(poi_path)
    buildings = {building.id: building for values in poi_categories.values() for building in values}
    agents: list[Agent] = []
    with Path(population_path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            longitude, latitude = _number(row.get("home_longitude")), _number(row.get("home_latitude"))
            if longitude is None or latitude is None:
                continue
            try:
                agent_id = int(row["agent_id"])
            except (KeyError, ValueError) as exc:
                raise ValueError("Population CSV requires integer agent_id values") from exc
            if agent_ids is not None and str(agent_id) not in agent_ids:
                continue
            if population_limit is not None and len(agents) >= population_limit:
                break
            home_id = f"home:{row.get('home_id') or agent_id}"
            home = Building(home_id, "home", longitude, latitude)
            buildings[home_id] = home
            role = _role(row.get("role", ""))
            work = _choose_anchor(home, poi_categories.get("workplace", []), int(config["seed"]), agent_id) if role in {"worker", "student_worker"} else None
            # Every resident receives a stable school anchor when one is
            # available. Students use it unconditionally; the scheduler uses
            # the calibrated latent participation rate for other residents.
            school = _choose_anchor(home, poi_categories.get("schools", []), int(config["seed"]) + 1, agent_id)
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


def write_ticks(path: str | Path, agents: list[Agent], legs: list[Leg], buildings: dict[str, Building], days: int, config: dict, *, trace_agent_ids: set[str] | None = None, seird_path: str | Path | None = None, vaccination_arrivals: dict[int, list[int]] | None = None) -> None:
    """Replay mobility using event queues and compact array-backed disease state."""
    tick_minutes, rng = int(config["tick_minutes"]), random.Random(int(config["seed"]))
    total_ticks = days * 1440 // tick_minutes
    print(f"Replaying mobility and disease transmission across {total_ticks:,} ticks...", flush=True)
    # Integer agent positions and NumPy arrays avoid repeated per-agent object
    # and dictionary lookups in the fixed-tick transmission loop.
    index_by_id = {agent.id: index for index, agent in enumerate(agents)}
    agent_ids = np.asarray([agent.id for agent in agents], dtype=np.int64)
    vaccinated = np.asarray([agent.vaccinated for agent in agents], dtype=np.bool_)
    mortality = np.asarray([agent.mortality_probability for agent in agents], dtype=np.float64)
    susceptible, exposed, infectious, recovered, dead = range(5)
    labels = ("Susceptible", "Exposed", "Infectious", "Recovered", "Dead")
    events: dict[int, list[Leg]] = defaultdict(list)
    for leg in legs:
        events[math.ceil(leg.arrive_absolute_minute / tick_minutes) * tick_minutes].append(leg)
    states = np.full(len(agents), susceptible, dtype=np.int8)
    ends = np.full(len(agents), np.inf, dtype=np.float64)
    infected_counts = np.zeros(len(agents), dtype=np.int32)
    previously_infected = np.zeros(len(agents), dtype=np.bool_)
    state_counts = [len(agents), 0, 0, 0, 0]
    current_location = [agent.home_id for agent in agents]
    current_activity = ["home"] * len(agents)
    occupants: dict[str, set[int]] = defaultdict(set)
    for index, agent in enumerate(agents): occupants[agent.home_id].add(index)
    infectious_ids: set[int] = set()
    for index in rng.sample(range(len(agents)), min(round(len(agents) * float(config["infectious_start_rate"])), len(agents))):
        states[index], previously_infected[index], ends[index] = infectious, True, rng.uniform(*config["infection_duration_days"]) * 1440
        infectious_ids.add(index); state_counts[susceptible] -= 1; state_counts[infectious] += 1
    progress: dict[int, list[int]] = defaultdict(list)
    def schedule(index: int) -> None:
        if math.isfinite(ends[index]): progress[math.ceil(ends[index] / tick_minutes) * tick_minutes].append(index)
    for index in infectious_ids: schedule(index)
    initial_infectious = len(infectious_ids)
    cumulative_infections = initial_infectious
    fields = ["tick", "agent_id", "disease_state", "lat", "lon", "n_infected", "agents_contacted", "needs", "location_category"]
    trace_ids = None if trace_agent_ids is None else {str(agent_id) for agent_id in trace_agent_ids}
    traced_indexes = list(range(len(agents))) if trace_ids is None else [index for index, agent_id in enumerate(agent_ids) if str(agent_id) in trace_ids]
    if trace_ids is None:
        print("Writing detailed tick traces for every simulated agent...", flush=True)
    else:
        print(f"Writing detailed tick traces for {len(trace_ids):,} representative agents; full-population SEIRD counts remain enabled...", flush=True)
    with Path(path).open("w", newline="", encoding="utf-8") as handle, (Path(seird_path).open("w", newline="", encoding="utf-8") if seird_path is not None else _NullWriter()) as seird_handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        seird_writer = csv.DictWriter(seird_handle, fieldnames=["tick", "minute", "susceptible", "exposed", "infectious", "recovered", "dead", "initial_infectious", "new_exposures", "cumulative_infection_events", "ever_infected"])
        if seird_path is not None:
            seird_writer.writeheader()
        for tick_number, absolute in enumerate(range(0, days * 1440, tick_minutes), 1):
            for index in (vaccination_arrivals or {}).get(absolute, []):
                vaccinated[index] = True; agents[index].vaccinated = 1
            for index in sorted(progress.pop(absolute, [])):
                if states[index] == exposed:
                    state_counts[exposed] -= 1; state_counts[infectious] += 1
                    states[index], ends[index] = infectious, absolute + rng.uniform(*config["infection_duration_days"]) * 1440; infectious_ids.add(index); schedule(index)
                elif states[index] == infectious:
                    infectious_ids.remove(index)
                    if rng.random() < mortality[index]:
                        occupants[current_location[index]].remove(index); states[index], ends[index] = dead, np.inf
                        state_counts[infectious] -= 1; state_counts[dead] += 1
                    else:
                        states[index], ends[index] = recovered, absolute + rng.uniform(*config["immunity_duration_days"]) * 1440; schedule(index)
                        state_counts[infectious] -= 1; state_counts[recovered] += 1
                else:
                    states[index], ends[index] = susceptible, np.inf
                    state_counts[recovered] -= 1; state_counts[susceptible] += 1
            for leg in events.pop(absolute, []):
                index = index_by_id[leg.agent_id]
                if states[index] != dead:
                    occupants[current_location[index]].remove(index); occupants[leg.destination_id].add(index)
                    current_location[index], current_activity[index] = leg.destination_id, leg.destination_kind
            contacts: dict[int, list[int]] = defaultdict(list); exposures: list[tuple[int, int]] = []
            for index in sorted(infectious_ids):
                people = sorted(occupants[current_location[index]] - {index})
                contact_cap = min(int(math.log2(len(people) + 1)), len(people))
                multiplier = max(1, int(config.get("contact_opportunity_multiplier", 1)))
                # A longer tick represents repeated former contact intervals.
                # Draw with replacement between batches, since the same pair
                # could meet in more than one five-minute interval.
                draws = rng.sample(people, contact_cap) if multiplier == 1 else [rng.choice(people) for _ in range(contact_cap * multiplier)]
                for other in draws:
                    contacts[index].append(other); contacts[other].append(index)
                    if states[other] == susceptible:
                        key = ("reinfection_chance_with_vaccine" if vaccinated[other] else "reinfection_chance") if previously_infected[other] else ("infection_chance_with_vaccine" if vaccinated[other] else "infection_chance")
                        if rng.random() < float(config[key]): exposures.append((index, other))
            new_exposures = 0
            for source, target in exposures:
                if states[target] == susceptible:
                    states[target], previously_infected[target], ends[target] = exposed, True, absolute + rng.uniform(*config["exposed_duration_days"]) * 1440; infected_counts[source] += 1; schedule(target)
                    state_counts[susceptible] -= 1; state_counts[exposed] += 1
                    new_exposures += 1
            cumulative_infections += new_exposures
            if seird_path is not None:
                seird_writer.writerow({"tick": absolute // tick_minutes, "minute": absolute, "susceptible": state_counts[susceptible], "exposed": state_counts[exposed], "infectious": state_counts[infectious], "recovered": state_counts[recovered], "dead": state_counts[dead], "initial_infectious": initial_infectious, "new_exposures": new_exposures, "cumulative_infection_events": cumulative_infections, "ever_infected": int(previously_infected.sum())})
            for index in traced_indexes:
                if states[index] == dead: continue
                agent, building = agents[index], buildings[current_location[index]]
                writer.writerow({"tick": absolute // tick_minutes, "agent_id": agent_ids[index], "disease_state": labels[states[index]], "lat": f"{building.latitude:.8f}", "lon": f"{building.longitude:.8f}", "n_infected": int(infected_counts[index]), "agents_contacted": json.dumps([int(agent_ids[other]) for other in sorted(set(contacts[index]))]), "needs": json.dumps({key: round(value, 4) for key, value in agent.needs.items()}, sort_keys=True), "location_category": current_activity[index]})
            _progress("Disease ticks", tick_number, total_ticks)


class _NullWriter:
    """Context manager used when aggregate SEIRD output is not requested."""
    def write(self, _value: str) -> int: return 0
    def __enter__(self): return self
    def __exit__(self, *_args): return False


def run_simulation(population_path: str | Path, poi_path: str | Path, output_dir: str | Path, *, config_path: str | Path | None = None, days: int | None = None, population_limit: int | None = None, agent_ids: set[str] | None = None, trace_agent_count: int | None = 1_000, seed: int | None = None, vaccination_model_path: str | Path | None = None, vaccination_outlets=None, calibrate_nhts: bool = True, refresh_nhts_calibration: bool = False) -> dict[str, Path]:
    """Run the independent need-based ABM and return its output paths."""
    config = load_config(config_path)
    if days is not None: config["simulation_days"] = days
    if seed is not None: config["seed"] = seed
    print("Starting Vaxim need-based ABM...", flush=True)
    if calibrate_nhts:
        _apply_cbsa_calibration(config, population_path, poi_path, refresh=refresh_nhts_calibration)
    agents, buildings = read_agents(population_path, poi_path, config, population_limit, agent_ids)
    scheduler, legs = NeedScheduler(buildings, config, int(config["seed"])), []
    total_days = int(config["simulation_days"])
    print(f"Building need-driven schedules for {len(agents):,} agents over {total_days:,} days...", flush=True)
    for day in range(total_days):
        for agent in agents:
            legs.extend(scheduler.build_day(agent, day))
        _progress("Daily schedules", day + 1, total_days)
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    paths = {"legs": output / "need_trip_legs.csv", "chains": output / "need_trip_chains.csv", "ticks": output / "need_agent_ticks.csv", "seird": output / "need_seird_counts.csv"}
    vaccination_arrivals: dict[int, list[int]] = defaultdict(list)
    if vaccination_model_path and vaccination_outlets:
        from .vaccination import _choice, load_vaccination_behavior
        model, rng = load_vaccination_behavior(vaccination_model_path), random.Random(int(config["seed"]))
        vaccinated_ids = {agent.id for agent in agents if agent.vaccinated}
        event_rows = []
        for outlet in vaccination_outlets:
            buildings.setdefault(outlet.outlet_id, Building(outlet.outlet_id, "vaccinating", outlet.longitude, outlet.latitude))
        for day in range(total_days):
            remaining = {outlet.outlet_id: outlet.capacity_on(day) for outlet in vaccination_outlets}
            for index, agent in enumerate(agents):
                if agent.id in vaccinated_ids or rng.random() >= model.daily_hazard(agent.attributes, rng):
                    continue
                outlet, distance, outcome = _choice(list(vaccination_outlets), agent.attributes, rng, remaining)
                if outlet is None:
                    continue
                remaining[outlet.outlet_id] -= 1; vaccinated_ids.add(agent.id)
                travel = max(1, math.ceil(distance / float(config["effective_speed_kph"]) * 60))
                depart = day * 1440 + 720; arrive = depart + travel; return_at = arrive + 90
                legs.extend((Leg(day, agent.id, "home", agent.home_id, "vaccinating", outlet.outlet_id, depart % 1440, arrive % 1440, depart, arrive), Leg(day, agent.id, "vaccinating", outlet.outlet_id, "home", agent.home_id, return_at % 1440, (return_at + travel) % 1440, return_at, return_at + travel)))
                vaccination_arrivals[math.ceil(arrive / int(config["tick_minutes"])) * int(config["tick_minutes"])].append(index)
                event_rows.append({"seed": int(config["seed"]), "day": day, "agent_id": agent.id, "outlet_id": outlet.outlet_id, "travel_km": f"{distance:.6f}", "outcome": outcome})
        events_path = output / "integrated_vaccination_events.csv"
        with events_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["seed", "day", "agent_id", "outlet_id", "travel_km", "outcome"]); writer.writeheader(); writer.writerows(event_rows)
        paths["vaccination_events"] = events_path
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
    write_ticks(paths["ticks"], agents, legs, buildings, total_days, config, trace_agent_ids=trace_ids, seird_path=paths["seird"], vaccination_arrivals=vaccination_arrivals)
    print("ABM run complete.", flush=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Vaxim's ASSIP-style need-based ABM.")
    parser.add_argument("population", help="Vaxim synthetic population CSV")
    parser.add_argument("pois", help="Vaxim mobility POI catalog CSV")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--config", help="Editable YAML scenario configuration")
    parser.add_argument("--days", type=int); parser.add_argument("--population-limit", type=int); parser.add_argument("--trace-agent-count", type=int, default=1_000, help="Representative agents with detailed ticks; use 0 for all agents"); parser.add_argument("--seed", type=int)
    parser.add_argument("--skip-nhts-calibration", action="store_true", help="Use the supplied config without loading a cached NHTS-CBSA profile")
    parser.add_argument("--refresh-nhts-calibration", action="store_true", help="Refit this CBSA's cached NHTS profile before running")
    args = parser.parse_args()
    paths = run_simulation(args.population, args.pois, args.output, config_path=args.config, days=args.days, population_limit=args.population_limit, trace_agent_count=args.trace_agent_count, seed=args.seed, calibrate_nhts=not args.skip_nhts_calibration, refresh_nhts_calibration=args.refresh_nhts_calibration)
    for name, path in paths.items(): print(f"{name}: {path}")


if __name__ == "__main__": main()
