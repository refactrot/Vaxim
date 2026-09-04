"""Placement plots for Vaxim generated artifacts."""
from __future__ import annotations
import csv
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vaxim.deployment.mua_optimizer import _load_mua_geometries
from vaxim.deployment.optimizer import Location, _point_in_geojson, geodesic_distance_km, load_client_activity_locations, load_poi_locations


def generate_pareto_frontier_plot(
    frontier_csv: str | Path,
    *,
    output_path: str | Path | None = None,
) -> Path:
    """Write a PNG showing the optimized radius for every fleet-budget cap."""

    frontier = Path(frontier_csv)
    if not frontier.is_file():
        raise FileNotFoundError(f"Optimizer frontier CSV was not found: {frontier}")
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    by_solution: dict[str, dict[str, str]] = {}
    for row in rows:
        solution_id = row.get("solution_id")
        if solution_id:
            by_solution.setdefault(solution_id, row)
    if not by_solution:
        raise ValueError(f"Optimizer frontier CSV has no solution rows: {frontier}")
    solutions = sorted(by_solution.values(), key=lambda row: int(row["budget"]))
    budgets = [int(row["budget"]) for row in solutions]
    radii = [float(row["radius_km"]) for row in solutions]
    selected = [int(row["mobile_van_count"]) for row in solutions]
    # Keep sensitivity-scenario charts separate when their CSVs share an
    # output directory.  The baseline name remains the documented default.
    image = Path(output_path) if output_path else frontier.with_suffix(".png")
    image.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    axis.plot(budgets, radii, color="#b42318", marker="o", linewidth=2)
    for budget, radius, vans in zip(budgets, radii, selected):
        axis.annotate(f"{vans} selected", (budget, radius), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8)
    axis.set_title("Mobile Vaccination-Van Pareto Frontier")
    axis.set_xlabel("Mobile-van budget cap")
    axis.set_ylabel("Minimum routine-path radius (km)")
    axis.set_xticks(budgets)
    axis.grid(axis="y", alpha=0.3)
    figure.savefig(image, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return image

def generate_split_triangle_tradeoff_plots(
    split_triangle_csv: str | Path,
    *,
    output_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Write fleet, routine-radius, and MUA-radius tradeoff plots."""

    source = Path(split_triangle_csv)
    if not source.is_file():
        raise FileNotFoundError(f"Split-triangle CSV was not found: {source}")
    with source.open(newline="", encoding="utf-8-sig") as handle:
        grouped: dict[str, dict[str, str]] = {}
        for row in csv.DictReader(handle):
            if row.get("profile_id"):
                grouped.setdefault(row["profile_id"], row)
    if not grouped:
        raise ValueError(f"Split-triangle CSV has no profile rows: {source}")
    records: list[dict[str, float | str | None]] = []
    for profile_id, row in sorted(grouped.items()):
        try:
            records.append({
                "profile": profile_id,
                "vans": float(row["fleet_cap"]),
                "routine_radius": float(row["routine_radius_km"]) if row.get("routine_radius_km") else None,
                "mua_radius": float(row["mua_radius_km"]) if row.get("mua_radius_km") else None,
                "routine_target": float(row.get("routine_coverage_target") or 0),
                "mua_target": float(row.get("mua_coverage_target") or 0),
            })
        except (KeyError, TypeError, ValueError):
            continue
    if not records:
        raise ValueError("No usable split-triangle profile metrics were found")
    destination = Path(output_dir) if output_dir else source.parent
    destination.mkdir(parents=True, exist_ok=True)
    def radius_label(target_key: str, name: str) -> str:
        targets = {float(record[target_key]) for record in records if float(record[target_key]) > 0}
        return f"{next(iter(targets)):.0%} {name} coverage radius (km)" if len(targets) == 1 else f"{name} coverage radius (km)"

    routine_label = radius_label("routine_target", "routine")
    mua_label = radius_label("mua_target", "MUA/P home-resident")

    def draw(x_key: str, y_key: str, x_label: str, y_label: str, name: str) -> Path:
        plotted = [record for record in records if record[x_key] is not None and record[y_key] is not None]
        if not plotted:
            raise ValueError(f"No profiles contain both {x_key} and {y_key}")
        image = destination / name
        figure, axis = plt.subplots(figsize=(7.5, 5.2), constrained_layout=True)
        xs = [float(record[x_key]) for record in plotted]
        ys = [float(record[y_key]) for record in plotted]
        axis.scatter(xs, ys, color="#175cd3", s=52, zorder=2)
        for record, x, y in zip(plotted, xs, ys):
            axis.annotate(str(record["profile"]), (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)
        axis.set_xlabel(x_label)
        axis.set_ylabel(y_label)
        axis.grid(alpha=0.3, zorder=0)
        figure.savefig(image, dpi=180, bbox_inches="tight")
        plt.close(figure)
        return image

    return {
        "vans_by_routine_radius": draw("routine_radius", "vans", routine_label, "Mobile-van fleet cap", "split_triangle_vans_by_routine_radius.png"),
        "vans_by_mua_radius": draw("mua_radius", "vans", mua_label, "Mobile-van fleet cap", "split_triangle_vans_by_mua_radius.png"),
        "routine_radius_by_mua_radius": draw("mua_radius", "routine_radius", mua_label, routine_label, "split_triangle_routine_radius_by_mua_radius.png"),
    }

def generate_split_triangle_priority_plot(
    split_triangle_csv: str | Path,
    fleet_cap: int,
    *,
    output_path: str | Path | None = None,
) -> Path:
    """Plot coverage versus desert priorities for one fixed total fleet size."""

    source = Path(split_triangle_csv)
    with source.open(newline="", encoding="utf-8-sig") as handle:
        profiles: dict[str, dict[str, str]] = {}
        for row in csv.DictReader(handle):
            if row.get("profile_id"):
                profiles.setdefault(row["profile_id"], row)
    points = []
    for profile_id, row in sorted(profiles.items()):
        try:
            if int(row["fleet_cap"]) == fleet_cap:
                points.append((profile_id, float(row["coverage_weight"]), float(row["desert_weight"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not points:
        raise ValueError(f"No split-triangle profiles have fleet cap K={fleet_cap}")
    destination = Path(output_path) if output_path else source.with_name(f"split_triangle_k{fleet_cap}_desert_vs_coverage.png")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.5, 5.2), constrained_layout=True)
    axis.plot([coverage for _profile, coverage, _desert in points], [desert for _profile, _coverage, desert in points], color="#175cd3", linewidth=1.5, zorder=1)
    axis.scatter([coverage for _profile, coverage, _desert in points], [desert for _profile, _coverage, desert in points], color="#175cd3", s=60, zorder=2)
    for profile, coverage, desert in points:
        axis.annotate(profile, (coverage, desert), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axis.set_title(f"K={fleet_cap}: coverage versus desert allocation priority")
    axis.set_xlabel("Coverage priority weight")
    axis.set_ylabel("Desert priority weight")
    axis.set_xlim(-.05, 1.05); axis.set_ylim(-.05, 1.05)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=.3)
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination

def generate_split_triangle_radius_tradeoff_plot(
    split_triangle_csv: str | Path,
    fleet_cap: int,
    *,
    output_path: str | Path | None = None,
) -> Path:
    """Plot achieved routine and MUA/P service radii for one fleet cap."""

    source = Path(split_triangle_csv)
    with source.open(newline="", encoding="utf-8-sig") as handle:
        profiles: dict[str, dict[str, str]] = {}
        for row in csv.DictReader(handle):
            if row.get("profile_id"):
                profiles.setdefault(row["profile_id"], row)
    points: list[tuple[str, float, float]] = []
    omitted: list[str] = []
    for profile_id, row in sorted(profiles.items()):
        try:
            if int(row["fleet_cap"]) != fleet_cap:
                continue
            points.append((profile_id, float(row["mua_radius_km"]), float(row["routine_radius_km"])))
        except (KeyError, TypeError, ValueError):
            omitted.append(profile_id)
    if not points:
        raise ValueError(f"No K={fleet_cap} profiles have both a routine and MUA/P service radius")
    destination = Path(output_path) if output_path else source.with_name(f"split_triangle_k{fleet_cap}_mua_vs_routine_radius.png")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.8, 5.2), constrained_layout=True)
    axis.plot([mua for _profile, mua, _routine in points], [routine for _profile, _mua, routine in points], color="#175cd3", linewidth=1.5, zorder=1)
    axis.scatter([mua for _profile, mua, _routine in points], [routine for _profile, _mua, routine in points], color="#175cd3", s=60, zorder=2)
    for profile, mua, routine in points:
        axis.annotate(profile, (mua, routine), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axis.set_title(f"K={fleet_cap}: MUA/P versus routine access tradeoff")
    axis.set_xlabel("MUA/P 95% home-resident coverage radius (km)")
    axis.set_ylabel("Routine 95% activity-path coverage radius (km)")
    axis.grid(alpha=.3)
    if omitted:
        axis.text(.02, .02, "Not plotted (one radius undefined): " + ", ".join(omitted), transform=axis.transAxes, fontsize=8, va="bottom")
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination

def generate_split_triangle_all_van_radius_tradeoff_plot(
    split_triangle_csv: str | Path,
    trip_legs_csv: str | Path,
    poi_csv: str | Path,
    population_csv: str | Path,
    mua_geojson: str | Path,
    fleet_cap: int,
    *,
    quantile: float = .99,
    output_path: str | Path | None = None,
) -> Path:
    """Plot routine and MUA/P access radii to the nearest van of either type."""

    if not 0 < quantile <= 1:
        raise ValueError("quantile must be in (0, 1]")
    source = Path(split_triangle_csv)
    with source.open(newline="", encoding="utf-8-sig") as handle:
        grouped: dict[str, list[dict[str, str]]] = {}
        for row in csv.DictReader(handle):
            if row.get("profile_id"):
                grouped.setdefault(row["profile_id"], []).append(row)
    pois = load_poi_locations(poi_csv)
    client_activities = load_client_activity_locations(trip_legs_csv, pois)
    geometries, _cache_key, _cached = _load_mua_geometries(mua_geojson)
    wanted_clients = set(client_activities)
    mua_homes: list[Location] = []
    with Path(population_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            client_id = (row.get("agent_id") or "").strip()
            if client_id not in wanted_clients:
                continue
            try:
                longitude, latitude = float(row["home_longitude"]), float(row["home_latitude"])
            except (KeyError, TypeError, ValueError):
                continue
            if any(min_lon <= longitude <= max_lon and min_lat <= latitude <= max_lat and _point_in_geojson(longitude, latitude, geometry) for geometry, (min_lon, min_lat, max_lon, max_lat) in geometries):
                mua_homes.append(Location(f"home:{client_id}", longitude, latitude))

    def percentile(values: list[float]) -> float:
        values.sort()
        return values[max(0, math.ceil(len(values) * quantile) - 1)]

    points: list[tuple[str, float, float]] = []
    for profile_id, rows in sorted(grouped.items()):
        common = rows[0]
        try:
            if int(common["fleet_cap"]) != fleet_cap:
                continue
        except (KeyError, TypeError, ValueError):
            continue
        vans = [Location(row["site_id"], float(row["longitude"]), float(row["latitude"])) for row in rows if row.get("row_type") in {"routine_van", "mua_van", "mobile_van"} and row.get("longitude") and row.get("latitude")]
        if not vans:
            continue
        routine_distances = [
            min(geodesic_distance_km(pois[activity_id].longitude, pois[activity_id].latitude, van.longitude, van.latitude) for activity_id in activities for van in vans)
            for activities in client_activities.values()
        ]
        mua_distances = [
            min(geodesic_distance_km(home.longitude, home.latitude, van.longitude, van.latitude) for van in vans)
            for home in mua_homes
        ]
        if mua_distances:
            points.append((profile_id, percentile(mua_distances), percentile(routine_distances)))
    if not points:
        raise ValueError(f"No K={fleet_cap} profiles have selected vans and MUA/P homes")
    destination = Path(output_path) if output_path else source.with_name(f"split_triangle_k{fleet_cap}_all_van_mua_vs_routine_radius.png")
    destination.parent.mkdir(parents=True, exist_ok=True)
    label = f"{quantile:.0%} access radius to nearest selected van (km)"
    figure, axis = plt.subplots(figsize=(6.8, 5.2), constrained_layout=True)
    axis.plot([mua for _profile, mua, _routine in points], [routine for _profile, _mua, routine in points], color="#175cd3", linewidth=1.5, zorder=1)
    axis.scatter([mua for _profile, mua, _routine in points], [routine for _profile, _mua, routine in points], color="#175cd3", s=60, zorder=2)
    for profile, mua, routine in points:
        axis.annotate(profile, (mua, routine), textcoords="offset points", xytext=(5, 5), fontsize=8)
    axis.set_title(f"K={fleet_cap}: all-van MUA/P versus routine access")
    axis.set_xlabel(f"MUA/P-home {label}")
    axis.set_ylabel(f"Routine-path {label}")
    axis.grid(alpha=.3)
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination

def write_all_van_access_frontier(
    allocation_csv: str | Path,
    trip_legs_csv: str | Path,
    poi_csv: str | Path,
    population_csv: str | Path,
    mua_geojson: str | Path,
    *,
    quantile: float = .90,
) -> tuple[Path, Path]:
    """Evaluate all allocation plans on shared all-van access metrics and filter dominance."""

    source = Path(allocation_csv)
    with source.open(newline="", encoding="utf-8-sig") as handle:
        grouped: dict[str, list[dict[str, str]]] = {}
        for row in csv.DictReader(handle):
            if row.get("profile_id"):
                grouped.setdefault(row["profile_id"], []).append(row)
    pois = load_poi_locations(poi_csv)
    activities = load_client_activity_locations(trip_legs_csv, pois)
    geometries, _cache_key, _cached = _load_mua_geometries(mua_geojson)
    homes: list[Location] = []
    with Path(population_csv).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if (row.get("agent_id") or "").strip() not in activities:
                continue
            try: longitude, latitude = float(row["home_longitude"]), float(row["home_latitude"])
            except (KeyError, TypeError, ValueError): continue
            if any(a <= longitude <= c and b <= latitude <= d and _point_in_geojson(longitude, latitude, geometry) for geometry, (a, b, c, d) in geometries):
                homes.append(Location("mua_home", longitude, latitude))
    if not homes:
        raise ValueError("No MUA/P homes matched the supplied evaluation population")
    def percentile(values: list[float]) -> float:
        return sorted(values)[math.ceil(len(values) * quantile) - 1]
    metrics: list[dict[str, object]] = []
    for profile_id, rows in sorted(grouped.items()):
        vans = [Location(row["site_id"], float(row["longitude"]), float(row["latitude"])) for row in rows if row.get("row_type") in {"routine_van", "mua_van", "mobile_van"} and row.get("longitude") and row.get("latitude")]
        if not vans: continue
        routine = percentile([min(geodesic_distance_km(pois[a].longitude, pois[a].latitude, van.longitude, van.latitude) for a in client_activities for van in vans) for client_activities in activities.values()])
        mua = percentile([min(geodesic_distance_km(home.longitude, home.latitude, van.longitude, van.latitude) for van in vans) for home in homes])
        first = rows[0]
        metrics.append({"profile_id": profile_id, "routine_vans": first.get("routine_van_count", ""), "mua_vans": first.get("mua_van_count", ""), "routine_radius_km": routine, "mua_home_radius_km": mua})
    for record in metrics:
        dominators = [other["profile_id"] for other in metrics if other is not record and other["routine_radius_km"] <= record["routine_radius_km"] and other["mua_home_radius_km"] <= record["mua_home_radius_km"] and (other["routine_radius_km"] < record["routine_radius_km"] or other["mua_home_radius_km"] < record["mua_home_radius_km"])]
        record["pareto_optimal"] = not dominators
        record["dominated_by"] = ";".join(str(value) for value in dominators)
    metrics_csv = source.with_name("all_van_access_metrics.csv")
    with metrics_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("profile_id", "routine_vans", "mua_vans", "routine_radius_km", "mua_home_radius_km", "pareto_optimal", "dominated_by")); writer.writeheader(); writer.writerows(metrics)
    figure, axis = plt.subplots(figsize=(7, 5.4), constrained_layout=True)
    for record in metrics:
        color = "#175cd3" if record["pareto_optimal"] else "#98a2b3"
        axis.scatter(record["mua_home_radius_km"], record["routine_radius_km"], color=color, s=60, zorder=2)
        axis.annotate(str(record["profile_id"]), (record["mua_home_radius_km"], record["routine_radius_km"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    frontier = sorted((record for record in metrics if record["pareto_optimal"]), key=lambda record: float(record["mua_home_radius_km"]))
    axis.plot([record["mua_home_radius_km"] for record in frontier], [record["routine_radius_km"] for record in frontier], color="#175cd3", linewidth=1.5, zorder=1)
    axis.set_title(f"All {quantile:.0%}-access allocation frontier")
    axis.set_xlabel("MUA/P-home radius to nearest selected van (km)")
    axis.set_ylabel("Routine-path radius to nearest selected van (km)")
    axis.grid(alpha=.3)
    plot = source.with_name("all_van_access_pareto_frontier.png")
    figure.savefig(plot, dpi=180, bbox_inches="tight"); plt.close(figure)
    return metrics_csv, plot
