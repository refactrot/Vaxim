"""ASSIP-style need-based daily mobility scheduler, adapted to longitude/latitude POIs."""
from __future__ import annotations

import csv
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

FLEXIBLE = ("restaurants", "recreation", "errands")


@dataclass(frozen=True)
class Building:
    id: str
    kind: str
    longitude: float
    latitude: float


@dataclass
class Leg:
    day: int
    agent_id: int
    origin_kind: str
    origin_id: str
    destination_kind: str
    destination_id: str
    depart_minute: int
    arrive_minute: int
    depart_absolute_minute: int
    arrive_absolute_minute: int


@dataclass
class Agent:
    id: int
    role: str
    home_id: str
    work_id: str | None
    school_id: str | None
    vaccinated: int
    candidates: dict[str, list[str]] = field(default_factory=dict)
    needs: dict[str, float] = field(default_factory=lambda: dict.fromkeys(FLEXIBLE, 0.0))
    last_need_update: int = 0
    mortality_probability: float = 0.0
    attributes: dict[str, str] = field(default_factory=dict)


def _haversine_km(first: Building, second: Building) -> float:
    radians = math.pi / 180
    dlat, dlon = (second.latitude - first.latitude) * radians, (second.longitude - first.longitude) * radians
    value = math.sin(dlat / 2) ** 2 + math.cos(first.latitude * radians) * math.cos(second.latitude * radians) * math.sin(dlon / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(value))


def zipf_weights(count: int, exponent: float) -> list[float]:
    if count < 1:
        return []
    raw = [1.0 / ((rank + 1) ** exponent) for rank in range(count)]
    total = sum(raw)
    return [value / total for value in raw]


def _role(value: str) -> str:
    text = (value or "").strip().casefold()
    if "student" in text and "work" in text:
        return "student_worker"
    if "student" in text:
        return "student"
    return "worker" if "work" in text else "nonworker"


class NeedScheduler:
    """Rebuild each agent's day from stable anchors and accumulating needs."""

    def __init__(self, buildings: dict[str, Building], config: dict, seed: int = 42):
        self.buildings, self.config, self.seed = buildings, config, seed

    def travel_minutes(self, origin: str, destination: str) -> int:
        speed = float(self.config["effective_speed_kph"])
        if speed <= 0:
            raise ValueError("effective_speed_kph must be positive")
        return max(1, math.ceil(_haversine_km(self.buildings[origin], self.buildings[destination]) / speed * 60))

    def is_school_participant(self, agent: Agent) -> bool:
        if agent.school_id not in self.buildings:
            return False
        # Students always use their school anchor; workers/nonworkers retain
        # ASSIP's stable latent school-participant mechanism.
        if agent.role in {"student", "student_worker"}:
            return True
        return random.Random(self.seed + agent.id * 2_000_033 + 71).random() < float(self.config["school_participation_probability"])

    def update_needs(self, agent: Agent, absolute_minute: int) -> None:
        elapsed = max(0, absolute_minute - agent.last_need_update) / 60
        for category in FLEXIBLE:
            agent.needs[category] += float(self.config["need_rates_per_hour"][category]) * elapsed
        agent.last_need_update = absolute_minute

    def choose_destination(self, agent: Agent, category: str, rng: random.Random, current_id: str) -> str | None:
        choices = [item for item in agent.candidates.get(category, []) if item != current_id]
        return rng.choices(choices, weights=zipf_weights(len(choices), float(self.config["zipf_exponent"])), k=1)[0] if choices else None

    def _append_leg(self, legs: list[Leg], day: int, agent: Agent, current_id: str, current_kind: str, destination_id: str, destination_kind: str, now: int) -> tuple[str, str, int]:
        travel = self.travel_minutes(current_id, destination_id)
        legs.append(Leg(day, agent.id, current_kind, current_id, destination_kind, destination_id, now % 1440, (now + travel) % 1440, now, now + travel))
        return destination_id, destination_kind, now + travel

    def _schedule_flexible(self, legs: list[Leg], agent: Agent, day: int, current_id: str, current_kind: str, now: int, limit: int, rng: random.Random) -> tuple[str, str, int]:
        threshold = float(self.config["need_threshold"])
        while True:
            self.update_needs(agent, now)
            eligible = [name for name in FLEXIBLE if agent.needs[name] >= threshold]
            if not eligible:
                return current_id, current_kind, now
            category = max(eligible, key=agent.needs.__getitem__)
            destination = self.choose_destination(agent, category, rng, current_id)
            if destination is None:
                return current_id, current_kind, now
            dwell = int(self.config["dwell_minutes"][category])
            if now + self.travel_minutes(current_id, destination) + dwell + self.travel_minutes(destination, agent.home_id) > limit:
                return current_id, current_kind, now
            current_id, current_kind, now = self._append_leg(legs, day, agent, current_id, current_kind, destination, category, now)
            now += dwell
            agent.needs[category] = max(0.0, agent.needs[category] - threshold) if self.config["retain_excess_need"] else 0.0
            agent.last_need_update = now
            if current_id != agent.home_id and rng.random() < float(self.config["flexible_return_home_probability"]):
                current_id, current_kind, now = self._append_leg(legs, day, agent, current_id, current_kind, agent.home_id, "home", now)

    def build_day(self, agent: Agent, day: int) -> list[Leg]:
        rng = random.Random(self.seed + agent.id * 1_000_003 + day)
        start, bedtime = day * 1440, int(self.config["bedtime_minute"])
        now = start + rng.randint(int(self.config["wake_minute_min"]), int(self.config["wake_minute_max"]))
        self.update_needs(agent, now)
        current_id, current_kind, legs = agent.home_id, "home", []
        if rng.random() < float(self.config["stay_home_probability"]):
            self.update_needs(agent, start + bedtime)
            return legs
        flexible_today = rng.random() < float(self.config["flexible_activity_day_probability"])
        mandatory_kind, mandatory_id = ("schools", agent.school_id) if self.is_school_participant(agent) else ("workplace", agent.work_id) if agent.role in {"worker", "student_worker"} and rng.random() < float(self.config["work_attendance_probability"]) else (None, None)
        mandatory_start = start + int(self.config["mandatory_start_minute"])
        mandatory_end = mandatory_start + int(self.config["mandatory_duration_minutes"])
        if mandatory_id in self.buildings:
            if flexible_today:
                current_id, current_kind, now = self._schedule_flexible(legs, agent, day, current_id, current_kind, now, mandatory_start, rng)
            travel = self.travel_minutes(current_id, mandatory_id)
            if now + travel <= mandatory_start:
                current_id, current_kind, now = self._append_leg(legs, day, agent, current_id, current_kind, mandatory_id, mandatory_kind, mandatory_start - travel)
                now = max(now, mandatory_end)
            elif now + travel <= mandatory_end:
                current_id, current_kind, now = self._append_leg(legs, day, agent, current_id, current_kind, mandatory_id, mandatory_kind, now)
                now = mandatory_end
        if flexible_today and current_id == mandatory_id and current_id != agent.home_id and rng.random() < float(self.config["mandatory_return_home_probability"]):
            current_id, current_kind, now = self._append_leg(legs, day, agent, current_id, current_kind, agent.home_id, "home", now)
        if flexible_today:
            current_id, current_kind, now = self._schedule_flexible(legs, agent, day, current_id, current_kind, now, start + bedtime, rng)
        if current_id != agent.home_id and now + self.travel_minutes(current_id, agent.home_id) <= start + bedtime:
            self._append_leg(legs, day, agent, current_id, current_kind, agent.home_id, "home", now)
        self.update_needs(agent, start + bedtime)
        return legs


def assign_candidates(agent: Agent, buildings: dict[str, Building], config: dict, seed: int) -> None:
    """Assign ASSIP-style stable, shuffled nearby candidate lists."""
    home, rng = buildings[agent.home_id], random.Random(seed + agent.id)
    threshold, radius = float(config["need_threshold"]), float(config["candidate_radius_km"])
    agent.needs = {category: rng.uniform(0.0, threshold) for category in FLEXIBLE}
    excluded = {agent.home_id, agent.work_id, agent.school_id}
    for category, count in config["candidate_counts"].items():
        pool = [building for building in buildings.values() if building.kind == category and building.id not in excluded]
        pool.sort(key=lambda building: _haversine_km(home, building))
        nearby = [building for building in pool if _haversine_km(home, building) <= radius] or pool
        chosen = [building.id for building in nearby[: max(int(count) * 4, int(count))]]
        rng.shuffle(chosen)
        agent.candidates[category] = chosen[: int(count)]


def write_legs(path: str | Path, legs: Iterable[Leg]) -> None:
    fields = list(Leg.__dataclass_fields__)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        writer.writerows({name: getattr(leg, name) for name in fields} for leg in legs)


def write_trip_chains(path: str | Path, agents: Iterable[Agent], legs: Iterable[Leg], days: int) -> None:
    grouped: dict[tuple[int, int], list[Leg]] = {}
    for leg in legs:
        grouped.setdefault((leg.day, leg.agent_id), []).append(leg)
    fields = ["day", "agent_id", "trip_count", "trip_chain", "location_id_chain", "depart_minute_chain", "arrive_minute_chain"]
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for day in range(days):
            for agent in sorted(agents, key=lambda item: item.id):
                daily = sorted(grouped.get((day, agent.id), []), key=lambda item: item.depart_absolute_minute)
                writer.writerow({"day": day, "agent_id": agent.id, "trip_count": len(daily), "trip_chain": json.dumps(["home", *[leg.destination_kind for leg in daily]], separators=(",", ":")), "location_id_chain": json.dumps([agent.home_id, *[leg.destination_id for leg in daily]], separators=(",", ":")), "depart_minute_chain": json.dumps([leg.depart_minute for leg in daily], separators=(",", ":")), "arrive_minute_chain": json.dumps([leg.arrive_minute for leg in daily], separators=(",", ":"))})
