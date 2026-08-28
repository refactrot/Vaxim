"""Estimate population-weighted vaccine demand for selected mobile-van sites."""
from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from vaxim.deployment.optimizer import geodesic_distance_km, load_poi_locations


@dataclass(frozen=True)
class _Site:
    site_id: str
    fleet_type: str
    longitude: float
    latitude: float
    access_radius_km: float


def _nearest_poi(site: _Site, poi_locations: dict[str, object]) -> tuple[str, str, float]:
    """Return the closest real activity POI for a mobile-stop display label."""

    nearest_id, nearest = min(
        poi_locations.items(),
        key=lambda item: geodesic_distance_km(site.longitude, site.latitude, item[1].longitude, item[1].latitude),
    )
    name = nearest.name or ""
    if not name or name == nearest_id or name.casefold().startswith("osm:"):
        category = (nearest.metadata or {}).get("category", "activity").replace("_", " ")
        name = f"Unnamed {category} POI"
    return nearest_id, name, geodesic_distance_km(
        site.longitude, site.latitude, nearest.longitude, nearest.latitude,
    )


def label_frontier_sites_with_nearest_pois(frontier_csv: str | Path, poi_csv: str | Path) -> Path:
    """Add nearest-POI labels to an optimizer frontier without changing IDs.

    ``site_id`` remains the stable OSM identifier used by the optimizers; the
    user-facing ``site_name`` becomes the nearest named activity POI.
    """

    source = Path(frontier_csv)
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields, rows = list(reader.fieldnames or ()), list(reader)
    for field in ("site_name", "nearest_poi_id", "nearest_poi_distance_km"):
        if field not in fields:
            fields.append(field)
    poi_locations = load_poi_locations(poi_csv)
    for row in rows:
        if not row.get("site_id") or not row.get("longitude") or not row.get("latitude"):
            continue
        site = _Site(
            site_id=row["site_id"], fleet_type=row.get("row_type") or "site",
            longitude=_number(row["longitude"], label="site longitude"),
            latitude=_number(row["latitude"], label="site latitude"), access_radius_km=0,
        )
        poi_id, poi_name, distance = _nearest_poi(site, poi_locations)
        row.update({"site_name": poi_name, "nearest_poi_id": poi_id, "nearest_poi_distance_km": f"{distance:.3f}"})
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return source


def _number(value: object, *, label: str) -> float:
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {label}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"Invalid {label}: {value!r}")
    return result


def _selected_sites(path: str | Path, fleet_type: str) -> tuple[_Site, ...]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    sites: dict[str, _Site] = {}
    for row in rows:
        if not row.get("site_id") or not row.get("longitude") or not row.get("latitude"):
            continue
        site_id = row["site_id"]
        sites[site_id] = _Site(
            site_id=site_id,
            fleet_type=fleet_type,
            longitude=_number(row["longitude"], label=f"{fleet_type} site longitude"),
            latitude=_number(row["latitude"], label=f"{fleet_type} site latitude"),
            access_radius_km=_number(row.get("radius_km"), label=f"{fleet_type} access radius"),
        )
    return tuple(sites.values())


def _agent_activities(trip_legs_csv: str | Path, poi_ids: set[str]) -> dict[str, set[str]]:
    activities: dict[str, set[str]] = defaultdict(set)
    with Path(trip_legs_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            agent_id = (row.get("agent_id") or "").strip()
            if not agent_id:
                continue
            for poi_id in ((row.get("origin_poi_id") or "").strip(), (row.get("destination_poi_id") or "").strip()):
                if poi_id in poi_ids:
                    activities[agent_id].add(poi_id)
    return activities


def _augment_solution_csv(path: str | Path, fleet_type: str, estimates: dict[tuple[str, str], dict[str, float]], labels: dict[tuple[str, str], tuple[str, str, float]]) -> None:
    source = Path(path)
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or ())
        rows = list(reader)
    added_fields = ("site_name", "nearest_poi_id", "nearest_poi_distance_km", "estimated_vaccine_users", "represented_assigned_population", "sampled_assigned_agents")
    for field in added_fields:
        if field not in fields:
            fields.append(field)
    for row in rows:
        estimate = estimates.get((fleet_type, row.get("site_id", "")))
        if estimate:
            nearest_id, nearest_name, nearest_distance = labels[(fleet_type, row.get("site_id", ""))]
            row.update({
                "site_name": nearest_name, "nearest_poi_id": nearest_id,
                "nearest_poi_distance_km": f"{nearest_distance:.3f}",
                "estimated_vaccine_users": f"{estimate['expected_users']:.3f}",
                "represented_assigned_population": f"{estimate['represented_population']:.3f}",
                "sampled_assigned_agents": f"{estimate['sampled_agents']:.3f}",
            })
        else:
            row.update({field: "" for field in added_fields})
    with source.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def estimate_mobile_van_demand(*, trip_legs_csv: str | Path, poi_csv: str | Path, sampled_population_csv: str | Path, routine_solution_csv: str | Path, mua_solution_csv: str | Path, output_csv: str | Path) -> Path:
    """Allocate modeled weighted demand among accessible selected mobile vans.

    Routine access is measured at an agent's recorded activity POIs; MUA access
    is measured at the agent's home. Each agent's weighted vaccine propensity is
    divided among all accessible mobile sites by inverse distance, so an agent
    is never counted more than once. Existing healthcare is not included here:
    this output estimates demand among the selected mobile-van resources.
    """

    routine_sites = _selected_sites(routine_solution_csv, "routine")
    mua_sites = _selected_sites(mua_solution_csv, "mua")
    sites = (*routine_sites, *mua_sites)
    destination = Path(output_csv)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = ("site_id", "site_name", "nearest_poi_id", "nearest_poi_distance_km", "fleet_type", "longitude", "latitude", "access_radius_km", "estimated_vaccine_users", "represented_assigned_population", "sampled_assigned_agents")
    if not sites:
        with destination.open("w", newline="", encoding="utf-8") as handle:
            csv.DictWriter(handle, fieldnames=fields).writeheader()
        return destination

    poi_locations = load_poi_locations(poi_csv)
    labels = {(site.fleet_type, site.site_id): _nearest_poi(site, poi_locations) for site in sites}
    activities = _agent_activities(trip_legs_csv, set(poi_locations))
    totals: dict[tuple[str, str], dict[str, float]] = {
        (site.fleet_type, site.site_id): {"expected_users": 0.0, "represented_population": 0.0, "sampled_agents": 0.0}
        for site in sites
    }
    with Path(sampled_population_csv).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"agent_id", "home_longitude", "home_latitude", "population_weight", "vaccine_probability"}
        if missing := required - set(reader.fieldnames or ()):
            raise ValueError(f"Sampled population CSV is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            agent_id = (row.get("agent_id") or "").strip()
            if not agent_id:
                continue
            weight = _number(row.get("population_weight"), label="population weight")
            propensity = _number(row.get("vaccine_probability"), label="vaccine probability")
            home_longitude = _number(row.get("home_longitude"), label="home longitude")
            home_latitude = _number(row.get("home_latitude"), label="home latitude")
            choices: list[tuple[_Site, float]] = []
            for site in routine_sites:
                distances = [
                    geodesic_distance_km(site.longitude, site.latitude, poi_locations[poi_id].longitude, poi_locations[poi_id].latitude)
                    for poi_id in activities.get(agent_id, ())
                ]
                if distances and (distance := min(distances)) <= site.access_radius_km + 1e-9:
                    choices.append((site, distance))
            for site in mua_sites:
                distance = geodesic_distance_km(site.longitude, site.latitude, home_longitude, home_latitude)
                if distance <= site.access_radius_km + 1e-9:
                    choices.append((site, distance))
            if not choices:
                continue
            attractiveness = [1 / max(0.25, distance) for _site, distance in choices]
            total_attractiveness = sum(attractiveness)
            for (site, _distance), attraction in zip(choices, attractiveness):
                share = attraction / total_attractiveness
                total = totals[(site.fleet_type, site.site_id)]
                total["expected_users"] += weight * propensity * share
                total["represented_population"] += weight * share
                total["sampled_agents"] += share
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for site in sites:
            total = totals[(site.fleet_type, site.site_id)]
            writer.writerow({
                "site_id": site.site_id, "site_name": labels[(site.fleet_type, site.site_id)][1],
                "nearest_poi_id": labels[(site.fleet_type, site.site_id)][0],
                "nearest_poi_distance_km": f"{labels[(site.fleet_type, site.site_id)][2]:.3f}", "fleet_type": site.fleet_type,
                "longitude": site.longitude, "latitude": site.latitude,
                "access_radius_km": site.access_radius_km,
                "estimated_vaccine_users": f"{total['expected_users']:.3f}",
                "represented_assigned_population": f"{total['represented_population']:.3f}",
                "sampled_assigned_agents": f"{total['sampled_agents']:.3f}",
            })
    _augment_solution_csv(routine_solution_csv, "routine", totals, labels)
    _augment_solution_csv(mua_solution_csv, "mua", totals, labels)
    return destination
