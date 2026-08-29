"""Assign seven days of weighted NHTS donor diaries to an existing population.

NHTS observes one travel day per respondent.  This module therefore composes a
week from independently sampled, role- and day-type-compatible donor days.  It
does not tune simulated outcomes to NHTS: each written chain is a sampled NHTS
chain and each non-home stop is paired to a real OSM feature.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .cbsa import NATIONAL_NHTS_CBSA
from vaxim.progress import report_progress


PURPOSE_TO_CATEGORY = {
    "1": "home", "2": "home", "3": "workplace", "4": "workplace", "8": "schools",
    "13": "restaurants", "15": "recreation", "16": "recreation", "17": "recreation",
    "19": "recreation", "5": "errands", "6": "errands", "7": "errands", "9": "errands",
    "10": "errands", "11": "errands", "12": "errands", "14": "errands", "18": "errands",
    "97": "errands",
}
WEEKDAY_TRAVEL_DAYS = {2, 3, 4, 5, 6}
ACTIVITY_CATEGORIES = ("workplace", "schools", "restaurants", "recreation", "errands")


@dataclass(frozen=True)
class Poi:
    poi_id: str
    category: str
    longitude: float
    latitude: float
    name: str
    attraction_weight: float


@dataclass(frozen=True)
class DonorLeg:
    origin: str
    destination: str
    departure_minute: int
    arrival_minute: int
    distance_miles: float


@dataclass(frozen=True)
class DonorDay:
    donor_id: str
    role: str
    day_type: str
    weight: float
    legs: tuple[DonorLeg, ...]


@dataclass(frozen=True)
class PoiIndex:
    """Small geographic grid that avoids sorting every POI for every trip."""
    pois: tuple[Poi, ...]
    cells: dict[tuple[int, int], tuple[Poi, ...]]
    cell_size: float = 0.02

    @classmethod
    def build(cls, pois: list[Poi], cell_size: float = 0.02) -> "PoiIndex":
        cells: dict[tuple[int, int], list[Poi]] = defaultdict(list)
        for poi in pois:
            cells[(math.floor(poi.longitude / cell_size), math.floor(poi.latitude / cell_size))].append(poi)
        return cls(tuple(pois), {key: tuple(value) for key, value in cells.items()}, cell_size)

    def nearby(self, origin: Poi, count: int) -> list[Poi]:
        if len(self.pois) <= count:
            return sorted(self.pois, key=lambda poi: _haversine_km(origin.longitude, origin.latitude, poi.longitude, poi.latitude))
        cell = (math.floor(origin.longitude / self.cell_size), math.floor(origin.latitude / self.cell_size))
        collected: list[Poi] = []
        # A square-ring search produces a local candidate set before the exact
        # Haversine ordering used by the gravity choice below.
        for radius in range(0, 50):
            for lon in range(cell[0] - radius, cell[0] + radius + 1):
                for lat in range(cell[1] - radius, cell[1] + radius + 1):
                    if radius and lon not in {cell[0] - radius, cell[0] + radius} and lat not in {cell[1] - radius, cell[1] + radius}:
                        continue
                    collected.extend(self.cells.get((lon, lat), ()))
            if len(collected) >= count:
                break
        if not collected:
            collected = list(self.pois)
        return sorted(collected, key=lambda poi: _haversine_km(origin.longitude, origin.latitude, poi.longitude, poi.latitude))[:count]


def _number(value: object, default: float = 0.0) -> float:
    try:
        number = float(str(value).strip())
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def _minute(value: object) -> int:
    text = str(value).strip()
    if not text or text.startswith("-") or not text.isdigit():
        return 0
    text = text.zfill(4)
    hour, minute = int(text[:-2]), int(text[-2:])
    return min(1439, max(0, hour * 60 + minute))


def _tag(element: dict, key: str) -> str:
    return str(element.get("tags", {}).get(key, "")).lower()


def _poi_coordinates(element: dict) -> tuple[float, float] | None:
    lat = element.get("lat", element.get("center", {}).get("lat"))
    lon = element.get("lon", element.get("center", {}).get("lon"))
    if lat is None or lon is None:
        return None
    return _number(lon, float("nan")), _number(lat, float("nan"))


def _poi_category(element: dict) -> str | None:
    amenity, leisure = _tag(element, "amenity"), _tag(element, "leisure")
    if amenity in {"restaurant", "cafe", "fast_food", "food_court"}:
        return "restaurants"
    if amenity in {"school", "college", "university", "kindergarten"}:
        return "schools"
    if leisure in {"park", "garden", "pitch", "sports_centre", "fitness_centre", "stadium", "playground", "swimming_pool"}:
        return "recreation"
    if _tag(element, "shop") or amenity in {"pharmacy", "bank", "post_office", "marketplace", "clinic", "doctors"}:
        return "errands"
    if _tag(element, "office") or _tag(element, "craft") or _tag(element, "building") in {"office", "commercial", "retail", "industrial"}:
        return "workplace"
    return None


def _attraction_weight(element: dict) -> float:
    tags = element.get("tags", {})
    capacity = _number(tags.get("capacity"), 0)
    levels = _number(tags.get("building:levels"), 0)
    # OSM rarely provides floor area. Capacity is best when supplied; levels are
    # a conservative, transparent proxy rather than a fabricated floor area.
    return max(1.0, capacity, levels * 10.0)


def build_poi_catalog(osm_activity_path: str | Path, output_path: str | Path) -> list[Poi]:
    """Convert Vaxim's cached OSM response to a real, capacity-weighted POI CSV."""
    payload = json.loads(Path(osm_activity_path).read_text(encoding="utf-8"))
    pois: list[Poi] = []
    for element in payload.get("elements", []):
        category = _poi_category(element)
        coordinates = _poi_coordinates(element)
        if category is None or coordinates is None or not all(math.isfinite(x) for x in coordinates):
            continue
        poi_id = f"osm:{element.get('type', 'node')}:{element.get('id')}"
        pois.append(Poi(poi_id, category, coordinates[0], coordinates[1], str(element.get("tags", {}).get("name", "")), _attraction_weight(element)))
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("poi_id", "category", "longitude", "latitude", "name", "attraction_weight"))
        writer.writeheader()
        writer.writerows(poi.__dict__ for poi in pois)
    return pois


def read_pois(path: str | Path) -> dict[str, list[Poi]]:
    result: dict[str, list[Poi]] = defaultdict(list)
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            category = row.get("category", "")
            if category in ACTIVITY_CATEGORIES:
                result[category].append(Poi(row["poi_id"], category, _number(row["longitude"]), _number(row["latitude"]), row.get("name", ""), max(1.0, _number(row.get("attraction_weight"), 1))))
    if not result:
        raise ValueError(f"No usable POIs in {path}")
    return result


def _donor_role(row: dict[str, str]) -> str:
    school = row.get("SCHTYP", "").strip()
    worker = row.get("WORKER", "").strip()
    if school and school not in {"-1", "-9", "0"}:
        return "student_worker" if worker in {"1", "01"} else "student"
    return "worker" if worker in {"1", "01"} else "nonworker"


def _agent_role(value: str) -> str:
    text = value.lower()
    if "student" in text and "work" in text:
        return "student_worker"
    if "student" in text:
        return "student"
    return "worker" if "work" in text else "nonworker"


def load_nhts_donor_days(person_path: str | Path, trip_path: str | Path, cbsa: str) -> dict[tuple[str, str], list[DonorDay]]:
    """Read 2017 NHTS person/trip files into role/day-type donor-day pools."""
    donors: dict[tuple[str, str], tuple[str, float, str]] = {}
    with Path(person_path).open(newline="", encoding="latin-1") as handle:
        for row in csv.DictReader(handle):
            if row.get("HH_CBSA", "").strip() != str(cbsa) or _number(row.get("R_AGE")) < 18:
                continue
            key = (row.get("HOUSEID", ""), row.get("PERSONID", ""))
            # Public-use fields are zero-padded (for example ``06``), so use
            # their numeric value rather than comparing raw strings.
            travel_day = int(_number(row.get("TRAVDAY"), 0))
            day_type = "weekday" if travel_day in WEEKDAY_TRAVEL_DAYS else "weekend"
            donors[key] = (_donor_role(row), max(1.0, _number(row.get("WTPERFIN"), 1)), day_type)
    if not donors and str(cbsa) != NATIONAL_NHTS_CBSA:
        print(f"No adult NHTS donors for CBSA {cbsa}; falling back to the national NHTS pool ({NATIONAL_NHTS_CBSA}).", flush=True)
        return load_nhts_donor_days(person_path, trip_path, NATIONAL_NHTS_CBSA)
    legs_by_donor: dict[tuple[str, str], list[DonorLeg]] = defaultdict(list)
    with Path(trip_path).open(newline="", encoding="latin-1") as handle:
        for row in csv.DictReader(handle):
            key = (row.get("HOUSEID", ""), row.get("PERSONID", ""))
            if key not in donors:
                continue
            # NHTS encodes purpose codes as zero-padded values (``03``), while
            # the published codebook uses integers (``3``).
            origin = PURPOSE_TO_CATEGORY.get(str(int(_number(row.get("WHYFROM"), 97))), "errands")
            destination = PURPOSE_TO_CATEGORY.get(str(int(_number(row.get("WHYTO"), 97))), "errands")
            legs_by_donor[key].append(DonorLeg(origin, destination, _minute(row.get("STRTTIME")), _minute(row.get("ENDTIME")), max(0.0, _number(row.get("TRPMILES")))))
    pools: dict[tuple[str, str], list[DonorDay]] = defaultdict(list)
    for key, (role, weight, day_type) in donors.items():
        legs = tuple(sorted(legs_by_donor[key], key=lambda leg: leg.departure_minute))
        donor = DonorDay(f"{key[0]}-{key[1]}", role, day_type, weight, legs)
        pools[(day_type, role)].append(donor)
        pools[(day_type, "all")].append(donor)
    if not pools:
        raise ValueError(f"No adult NHTS donors found for CBSA {cbsa}")
    return pools


def _haversine_km(lon_a: float, lat_a: float, lon_b: float, lat_b: float) -> float:
    radians = math.pi / 180
    lat_delta, lon_delta = (lat_b - lat_a) * radians, (lon_b - lon_a) * radians
    a = math.sin(lat_delta / 2) ** 2 + math.cos(lat_a * radians) * math.cos(lat_b * radians) * math.sin(lon_delta / 2) ** 2
    return 6371.0088 * 2 * math.asin(math.sqrt(a))


def _weighted_choice(items: list, weights: list[float], rng: random.Random):
    total = sum(weights)
    if total <= 0:
        return rng.choice(items)
    cutoff, cumulative = rng.random() * total, 0.0
    for item, weight in zip(items, weights):
        cumulative += weight
        if cumulative >= cutoff:
            return item
    return items[-1]


def _choose_poi(origin: Poi, candidates: PoiIndex, target_miles: float, rng: random.Random, candidate_count: int) -> Poi:
    nearby = candidates.nearby(origin, candidate_count)
    target_km = max(0.5, target_miles * 1.60934)
    weights = []
    for poi in nearby:
        distance = _haversine_km(origin.longitude, origin.latitude, poi.longitude, poi.latitude)
        # Attraction (capacity proxy) and both generalized distance/time and
        # donor-distance fidelity enter the discrete spatial-choice probability.
        weights.append(poi.attraction_weight * math.exp(-distance / target_km) * math.exp(-abs(distance - target_km) / target_km))
    return _weighted_choice(nearby, weights, rng)


def _population_rows(path: str | Path, limit: int | None) -> Iterable[dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if limit is not None and index >= limit:
                return
            yield row


def _population_count(path: str | Path, limit: int | None) -> int:
    with Path(path).open(encoding="utf-8") as handle:
        total = max(0, sum(1 for _ in handle) - 1)
    return min(total, limit) if limit is not None else total


def _sampling_stratum(row: dict[str, str]) -> tuple[str, str, str, str]:
    """Return a stable, policy-relevant stratum for mobility sampling."""

    return (
        row.get("tract_geoid", ""),
        row.get("age_group", ""),
        row.get("sex", ""),
        row.get("race_ethnicity", ""),
    )


def vaccine_probability(row: dict[str, str]) -> float:
    """Return modeled vaccine uptake propensity for an eligible campaign.

    This is a transparent starting propensity, not a clinical prediction or a
    calibrated forecast. It must be calibrated against local uptake data before
    being presented as an expected number of vaccinations.
    """

    score = -0.35
    text = lambda field: (row.get(field) or "").strip().lower()
    if text("vaccinated") in {"1", "true", "yes"}:
        score += 0.80
    if text("health_insured") in {"1", "true", "yes"}:
        score += 0.35
    score += {
        "18-29": -0.20, "30-49": 0.0, "50-64": 0.25,
        "65_plus": 0.45, "65+": 0.45,
    }.get(text("age_group"), 0.0)
    if text("household_income") in {"under_50000", "under_50k", "less_than_50000"}:
        score -= 0.15
    safety = text("survey_COV35")
    if "very safe" in safety:
        score += 0.45
    elif "somewhat safe" in safety:
        score += 0.20
    elif "not too confident" in safety:
        score -= 0.30
    elif "not at all" in safety or "very unsafe" in safety:
        score -= 0.60
    probability = 1 / (1 + math.exp(-score))
    return round(min(0.98, max(0.02, probability)), 6)


def stratified_population_sample(path: str | Path, sample_size: int | None, *, seed: int) -> list[dict[str, str | float]]:
    """Randomly sample agents and attach inverse-probability demand weights.

    Sampling preserves tract, age, sex, and race/ethnicity composition. The
    selected ``population_weight`` values sum to the full synthetic population.
    """

    with Path(path).open(newline="", encoding="utf-8") as handle:
        population = list(csv.DictReader(handle))
    if not population:
        raise ValueError(f"Synthetic population {path} contains no agents")
    target = len(population) if sample_size is None else min(len(population), max(1, sample_size))
    strata: dict[tuple[str, str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in population:
        strata[_sampling_stratum(row)].append(row)
    allocations = {key: 1 if target >= len(strata) else 0 for key in strata}
    remaining = target - sum(allocations.values())
    while remaining > 0:
        eligible = [key for key in strata if allocations[key] < len(strata[key])]
        if not eligible:
            raise ValueError("Unable to allocate the requested stratified sample")
        key = max(
            eligible,
            key=lambda value: (
                target * len(strata[value]) / len(population) - allocations[value],
                len(strata[value]), value,
            ),
        )
        allocations[key] += 1
        remaining -= 1
    rng = random.Random(seed)
    selected: list[dict[str, str | float]] = []
    for key in sorted(strata):
        rows, count = strata[key], allocations[key]
        if not count:
            continue
        weight = len(rows) / count
        for row in rng.sample(rows, count):
            selected.append({**row, "population_weight": weight, "vaccine_probability": vaccine_probability(row)})
    return sorted(selected, key=lambda row: str(row.get("agent_id", "")))


def _print_assignment_progress(current: int, total: int) -> None:
    if report_progress("Assigning weekly trip chains", current, total):
        return
    width = 30
    fraction = current / total if total else 1.0
    filled = round(width * fraction)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\rAssigning weekly trip chains: [{bar}] {current:,}/{total:,} ({fraction:.0%})", end="", flush=True)


def assign_weekly_trip_chains(population_path: str | Path, poi_path: str | Path, person_path: str | Path, trip_path: str | Path, *, cbsa: str, output_dir: str | Path, seed: int = 20260823, population_limit: int | None = None, candidate_count: int = 100) -> dict[str, Path]:
    """Write seven NHTS-donor days and real-POI legs for each existing agent."""
    pois = {category: PoiIndex.build(values) for category, values in read_pois(poi_path).items()}
    pools = load_nhts_donor_days(person_path, trip_path, cbsa)
    sampled_population = stratified_population_sample(population_path, population_limit, seed=seed)
    total_agents = len(sampled_population)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {"legs": output / "weekly_trip_legs.csv", "visits": output / "weekly_visits.csv", "chains": output / "weekly_trip_chains.csv", "anchors": output / "weekly_anchor_assignments.csv", "sample": output / "weekly_assignment_population_sample.csv", "summary": output / "weekly_assignment_summary.json"}
    with paths["sample"].open("w", newline="", encoding="utf-8") as sample_handle:
        sample_writer = csv.DictWriter(sample_handle, fieldnames=tuple(sampled_population[0]))
        sample_writer.writeheader(); sample_writer.writerows(sampled_population)
    with paths["legs"].open("w", newline="", encoding="utf-8") as leg_handle, paths["visits"].open("w", newline="", encoding="utf-8") as visit_handle, paths["chains"].open("w", newline="", encoding="utf-8") as chain_handle, paths["anchors"].open("w", newline="", encoding="utf-8") as anchor_handle:
        agent_fields = ("population_weight", "vaccine_probability")
        leg_writer = csv.DictWriter(leg_handle, fieldnames=("agent_id", *agent_fields, "day_index", "day_type", "trip_number", "donor_id", "origin_poi_id", "destination_poi_id", "origin_category", "destination_category", "departure_minute", "arrival_minute", "distance_km", "estimated_travel_minutes"))
        visit_writer = csv.DictWriter(visit_handle, fieldnames=("agent_id", *agent_fields, "day_index", "day_type", "visit_number", "donor_id", "poi_id", "category", "arrival_minute", "departure_minute", "duration_minutes"))
        chain_writer = csv.DictWriter(chain_handle, fieldnames=("agent_id", *agent_fields, "day_index", "day_type", "donor_id", "trip_count", "complete_chain"))
        anchor_writer = csv.DictWriter(anchor_handle, fieldnames=("agent_id", *agent_fields, "anchor_category", "poi_id", "longitude", "latitude", "name", "population_work_id", "assignment_method"))
        leg_writer.writeheader(); visit_writer.writeheader(); chain_writer.writeheader(); anchor_writer.writeheader()
        agent_count = leg_count = 0
        _print_assignment_progress(0, total_agents)
        for row in sampled_population:
            agent_count += 1
            agent_id = row["agent_id"]
            agent_values = {"population_weight": row["population_weight"], "vaccine_probability": row["vaccine_probability"]}
            home = Poi(f"home:{row.get('home_id', agent_id)}", "home", _number(row.get("home_longitude")), _number(row.get("home_latitude")), "", 1)
            role = _agent_role(row.get("role", ""))
            rng = random.Random(f"{seed}:{agent_id}")
            anchors: dict[str, Poi] = {}
            for category in (("workplace",) if role == "worker" else ("schools",) if role == "student" else ("workplace", "schools") if role == "student_worker" else ()):
                anchors[category] = _choose_poi(home, pois[category], 8.0, rng, candidate_count)
                anchor = anchors[category]
                anchor_writer.writerow({"agent_id": agent_id, **agent_values, "anchor_category": category, "poi_id": anchor.poi_id, "longitude": anchor.longitude, "latitude": anchor.latitude, "name": anchor.name, "population_work_id": row.get("work_id", ""), "assignment_method": "gravity_from_home"})
            for day_index, day_type in enumerate(("weekday", "weekday", "weekday", "weekday", "weekday", "weekend", "weekend")):
                # A role can appear in the NHTS extract only on the opposite
                # day type; an empty specific pool must fall back as well.
                pool = pools.get((day_type, role)) or pools.get((day_type, "all"))
                if not pool:
                    raise ValueError(f"No {day_type} NHTS donor pool is available for CBSA {cbsa}")
                donor = _weighted_choice(pool, [item.weight for item in pool], rng)
                current, categories = home, ["home"]
                for trip_number, leg in enumerate(donor.legs, 1):
                    destination_category = leg.destination
                    if destination_category == "home":
                        destination = home
                    elif destination_category in anchors:
                        destination = anchors[destination_category]
                    else:
                        destination = _choose_poi(current, pois[destination_category], leg.distance_miles, rng, candidate_count)
                    distance_km = _haversine_km(current.longitude, current.latitude, destination.longitude, destination.latitude)
                    leg_writer.writerow({"agent_id": agent_id, **agent_values, "day_index": day_index, "day_type": day_type, "trip_number": trip_number, "donor_id": donor.donor_id, "origin_poi_id": current.poi_id, "destination_poi_id": destination.poi_id, "origin_category": current.category, "destination_category": destination.category, "departure_minute": leg.departure_minute, "arrival_minute": leg.arrival_minute, "distance_km": round(distance_km, 4), "estimated_travel_minutes": round(distance_km / 35 * 60, 2)})
                    next_departure = donor.legs[trip_number].departure_minute if trip_number < len(donor.legs) else 1440
                    departure = max(leg.arrival_minute, next_departure)
                    visit_writer.writerow({"agent_id": agent_id, **agent_values, "day_index": day_index, "day_type": day_type, "visit_number": trip_number, "donor_id": donor.donor_id, "poi_id": destination.poi_id, "category": destination_category, "arrival_minute": leg.arrival_minute, "departure_minute": departure, "duration_minutes": departure - leg.arrival_minute})
                    current = destination; categories.append(destination_category); leg_count += 1
                chain_writer.writerow({"agent_id": agent_id, **agent_values, "day_index": day_index, "day_type": day_type, "donor_id": donor.donor_id, "trip_count": len(donor.legs), "complete_chain": "->".join(categories)})
            if agent_count % 1_000 == 0 or agent_count == total_agents:
                _print_assignment_progress(agent_count, total_agents)
        print()
    paths["summary"].write_text(json.dumps({"agents": agent_count, "represented_population": sum(float(row["population_weight"]) for row in sampled_population), "days": agent_count * 7, "trip_legs": leg_count, "sampling": "random stratified sample by tract, age group, sex, and race/ethnicity with inverse-probability weights", "vaccine_probability": "modeled uptake propensity; not calibrated demand", "method": "weighted NHTS donor-day assignment with gravity POI pairing; no calibration"}, indent=2), encoding="utf-8")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Assign a week of weighted NHTS donor chains to Vaxim agents and real OSM POIs.")
    parser.add_argument("population"); parser.add_argument("pois")
    parser.add_argument("--nhts-persons", required=True); parser.add_argument("--nhts-trips", required=True); parser.add_argument("--cbsa", required=True)
    parser.add_argument("--output", required=True); parser.add_argument("--seed", type=int, default=20260823); parser.add_argument("--population-limit", type=int); parser.add_argument("--poi-candidate-count", type=int, default=100)
    args = parser.parse_args()
    paths = assign_weekly_trip_chains(args.population, args.pois, args.nhts_persons, args.nhts_trips, cbsa=args.cbsa, output_dir=args.output, seed=args.seed, population_limit=args.population_limit, candidate_count=args.poi_candidate_count)
    print("Wrote weekly donor-trip assignment:")
    for name, path in paths.items(): print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
