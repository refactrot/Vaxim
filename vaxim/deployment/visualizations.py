"""Publication-quality diagnostics for completed Vaxim mobility assignments."""
from __future__ import annotations

import csv
import html
import json
import math
import re
import shutil
from pathlib import Path
from typing import Iterable, Mapping

import matplotlib
from PIL import Image, ImageOps

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vaxim.mobility.weekly_validation import validate_weekly_assignment
from vaxim.progress import report_progress
from vaxim.routing import NoPathError, load_road_graph
from vaxim.deployment.mua_optimizer import _load_mua_geometries
from vaxim.deployment.optimizer import Location, _point_in_geojson, geodesic_distance_km, load_client_activity_locations, load_poi_locations


_HEX_COLOR = re.compile(r"^#?[0-9a-fA-F]{6}$")


def tint_picture(picture: str | Path | Image.Image, hex_code: str) -> Image.Image:
    """Return a PNG image tinted with ``hex_code`` while preserving its alpha.

    ``picture`` may be a PNG path or an already-open Pillow image.  The input
    image is not modified; the caller receives a new RGBA image.
    """

    if not isinstance(hex_code, str) or not _HEX_COLOR.fullmatch(hex_code):
        raise ValueError("hex_code must be a six-digit hexadecimal color, e.g. '#175cd3'")
    color = f"#{hex_code.lstrip('#')}"

    if isinstance(picture, Image.Image):
        image = picture.copy()
    else:
        path = Path(picture)
        if path.suffix.lower() != ".png":
            raise ValueError("picture must be a PNG file")
        with Image.open(path) as source:
            if source.format != "PNG":
                raise ValueError("picture must be a PNG file")
            image = source.copy()

    rgba = image.convert("RGBA")
    tinted = ImageOps.colorize(rgba.convert("L"), black="#000000", white=color)
    tinted.putalpha(rgba.getchannel("A"))
    return tinted


def generate_optimizer_map(
    frontier_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    row_number: int = 1,
    output_path: str | Path | None = None,
    mua_geojson: str | Path | None = None,
) -> Path:
    """Write a Leaflet HTML map for the solution represented by a CSV row.

    ``row_number`` is one-based among data rows (not including the header). All
    rows with that selected row's ``solution_id`` are rendered together.
    """

    frontier = Path(frontier_csv)
    healthcare = Path(healthcare_csv)
    if not frontier.is_file():
        raise FileNotFoundError(f"Optimizer frontier CSV was not found: {frontier}")
    if not healthcare.is_file():
        raise FileNotFoundError(f"Healthcare CSV was not found: {healthcare}")
    if row_number < 1:
        raise ValueError("row_number must be at least 1")
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        frontier_rows = list(csv.DictReader(handle))
    if row_number > len(frontier_rows):
        raise IndexError(f"Optimizer frontier has {len(frontier_rows)} data rows; cannot select row {row_number}")
    selected_row = frontier_rows[row_number - 1]
    solution_id = selected_row.get("solution_id")
    selected_sites = [row for row in frontier_rows if row.get("solution_id") == solution_id and row.get("row_type") == "mobile_van"]
    with healthcare.open(newline="", encoding="utf-8-sig") as handle:
        healthcare_rows = list(csv.DictReader(handle))
    def valid_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
        valid: list[dict[str, str]] = []
        for row in rows:
            try:
                float(row["latitude"]); float(row["longitude"])
            except (KeyError, TypeError, ValueError):
                continue
            valid.append(row)
        return valid
    selected_sites, healthcare_rows = valid_rows(selected_sites), valid_rows(healthcare_rows)
    all_locations = selected_sites + healthcare_rows
    if not all_locations:
        raise ValueError("The selected solution and healthcare inventory contain no mappable coordinates")
    center_lat = sum(float(row["latitude"]) for row in all_locations) / len(all_locations)
    center_lon = sum(float(row["longitude"]) for row in all_locations) / len(all_locations)
    radius_m = float(selected_row.get("radius_km") or 0) * 1000
    output = Path(output_path) if output_path else frontier.with_name(f"{solution_id}_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    markers: list[str] = []
    for row in healthcare_rows:
        label = html.escape(row.get("name") or row.get("source_id") or "Healthcare location")
        markers.append(f"L.circleMarker([{float(row['latitude'])}, {float(row['longitude'])}], {{radius: 5, color: '#18794e', fillOpacity: 0.8}}).addTo(map).bindPopup('<b>Existing healthcare</b><br>{label}');")
    for row in selected_sites:
        label = html.escape(row.get("site_name") or row.get("site_id") or "Parking location")
        latitude, longitude = float(row["latitude"]), float(row["longitude"])
        markers.append(f"L.marker([{latitude}, {longitude}], {{title: '{label}'}}).addTo(map).bindPopup('<b>Mobile vaccination van</b><br>{label}');")
        markers.append(f"L.circle([{latitude}, {longitude}], {{radius: {radius_m:.3f}, color: '#b42318', fillColor: '#f04438', fillOpacity: 0.08, weight: 1}}).addTo(map);")
    title = html.escape(solution_id or "optimizer solution")
    mua_script = ""
    mua_legend = ""
    if mua_geojson is not None:
        mua_path = Path(mua_geojson)
        if not mua_path.is_file():
            raise FileNotFoundError(f"MUA GeoJSON was not found: {mua_path}")
        with mua_path.open(encoding="utf-8") as handle:
            mua_data = json.load(handle)
        if mua_data.get("type") != "FeatureCollection":
            raise ValueError("MUA GeoJSON must be a FeatureCollection")
        mua_count = len(mua_data.get("features", []))
        if mua_count:
            mua_json = json.dumps(mua_data, separators=(",", ":")).replace("</", "<\\/")
            mua_script = f"""const muaLayer=L.geoJSON({mua_json},{{style:{{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:0.18}},onEachFeature:(feature,layer)=>{{const p=feature.properties||{{}};layer.bindPopup('<b>HRSA MUA/P designation</b><br>'+String(p.SERVICE_AREA_NAME||p.SOURCE_ID||'Designation'));}}}}).addTo(map);"""
            mua_legend = "<br>Purple overlay: HRSA MUA/P designation"
    output.write_text(f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>Mobile vaccination vans - {title}</title>
<link rel=\"stylesheet\" href=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.css\"><style>body{{margin:0;font-family:system-ui,sans-serif}}#map{{height:100vh}}.legend{{background:#fff;padding:8px;border-radius:4px}}</style></head>
<body><div id=\"map\"></div><script src=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.js\"></script><script>
const map=L.map('map').setView([{center_lat:.7f},{center_lon:.7f}],11);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);
{mua_script}
{''.join(markers)}
const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const d=L.DomUtil.create('div','legend');d.innerHTML='<b>{title}</b><br>Green: existing healthcare<br>Pin/red circle: mobile van and radius{mua_legend}';return d;}};legend.addTo(map);
</script></body></html>""", encoding="utf-8")
    return output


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


def generate_all_optimizer_maps(
    frontier_csv: str | Path,
    healthcare_csv: str | Path,
) -> list[Path]:
    """Generate one map for every unique ``solution_id`` in a frontier CSV."""

    frontier = Path(frontier_csv)
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    first_rows: dict[str, int] = {}
    for row_number, row in enumerate(rows, 1):
        solution_id = row.get("solution_id")
        if solution_id:
            first_rows.setdefault(solution_id, row_number)
    return [generate_optimizer_map(frontier, healthcare_csv, row_number=row_number) for row_number in first_rows.values()]


def generate_optimizer_slider_map(
    frontier_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    output_path: str | Path | None = None,
) -> Path:
    """Write one slider-controlled baseline map spanning every frontier budget."""

    frontier, healthcare = Path(frontier_csv), Path(healthcare_csv)
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    with healthcare.open(newline="", encoding="utf-8-sig") as handle:
        health = [row for row in csv.DictReader(handle) if row.get("latitude") and row.get("longitude")]
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        if row.get("solution_id"):
            grouped.setdefault(row["solution_id"], []).append(row)
    solutions: dict[str, dict[str, object]] = {}
    for solution_rows in grouped.values():
        common = solution_rows[0]
        try:
            radius_m = float(common.get("radius_km") or 0) * 1000
        except (KeyError, ValueError):
            continue
        solution_key = common.get("profile_id") or common.get("budget")
        if not solution_key:
            continue
        sites = [
            {"lat": float(row["latitude"]), "lon": float(row["longitude"]), "id": row.get("site_name") or row.get("site_id") or "Parking location"}
            for row in solution_rows
            if row.get("row_type") in {"mobile_van", "routine_van", "mua_van"} and row.get("latitude") and row.get("longitude")
        ]
        label = solution_key if common.get("profile_id") else f"k={solution_key}"
        solutions[solution_key] = {"sites": sites, "radius": radius_m, "selected": int(common.get("mobile_van_count") or len(sites)), "label": label}
    if not solutions:
        raise ValueError(f"Optimizer frontier CSV has no valid solutions: {frontier}")
    points = [{"lat": float(row["latitude"]), "lon": float(row["longitude"])} for row in health]
    for solution in solutions.values():
        points.extend(solution["sites"])
    if not points:
        raise ValueError("The optimizer frontier and healthcare inventory contain no mappable coordinates")
    center = (sum(point["lat"] for point in points) / len(points), sum(point["lon"] for point in points) / len(points))
    payload = json.dumps({"solutions": solutions, "health": health}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else frontier.with_name(f"{frontier.stem}_slider_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Mobile-van placement frontier</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#controls{{height:58px;padding:8px 16px;box-sizing:border-box;background:#fff;position:relative;z-index:2}}#map{{height:calc(100vh - 58px)}}.van-pin{{background:transparent;border:0}}.legend{{background:#fff;padding:8px}}</style></head><body><div id="controls"><b>Plan: <span id="value"></span></b><input id="slider" type="range" min="0" max="{len(solutions)-1}" value="0" step="1" style="width:280px"><span id="detail"></span></div><div id="map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>const data={payload},ks=Object.keys(data.solutions),map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{{radius:4,color:'#18794e',fillOpacity:.8}}).addTo(map).bindPopup('Existing healthcare'));const vans=L.layerGroup().addTo(map),s=document.getElementById('slider'),v=document.getElementById('value'),d=document.getElementById('detail');function pinIcon(){{const svg='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({{className:'van-pin',html:svg,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]}})}}function draw(){{const z=data.solutions[ks[s.value]];v.textContent=z.label;d.textContent=' — '+z.selected+' selected, radius '+(z.radius/1000).toFixed(3)+' km';vans.clearLayers();z.sites.forEach(x=>{{L.marker([x.lat,x.lon],{{icon:pinIcon()}}).addTo(vans).bindPopup('Mobile vaccination van: '+x.id);L.circle([x.lat,x.lon],{{radius:z.radius,color:'#175cd3',fillColor:'#175cd3',fillOpacity:.08,weight:1}}).addTo(vans)}})}}s.oninput=draw;draw();const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const box=L.DomUtil.create('div','legend');box.innerHTML='Green: existing healthcare<br>Blue pin/circle: mobile van and optimized radius';return box}};legend.addTo(map);</script></body></html>''', encoding="utf-8")
    return output


def _write_epsilon_triangle_map_html(output: Path, payload: str, center: tuple[float, float]) -> Path:
    """Write the interactive ε-priority map and its floating triangle control."""

    document = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ε-constraint placement triangle</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}*{box-sizing:border-box}body{margin:0}#map{height:100vh}.van-pin{background:transparent;border:0}.legend,.prioritization{background:#0a1725e8;color:#e9f2ff;padding:8px;border:1px solid #ffffff20;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px);border-radius:10px}.prioritization{width:250px}.prioritization h2{margin:0 0 4px;font-size:15px}.priority-legend{border-top:1px solid #ffffff20;margin-top:7px;padding-top:6px}.legend-row{display:flex;align-items:center;gap:6px;line-height:20px;font-size:12px;color:#cbd9e7}.legend-icon{display:inline-flex;width:18px;height:18px;align-items:center;justify-content:center;flex:0 0 18px}.legend-dot{width:9px;height:9px;border-radius:50%;background:#18794e}.legend-square{width:12px;height:12px;background:rgba(182,95,207,.16);border:1px solid rgb(122,62,157)}.legend-pin{width:14px;height:16px}.legend-line{width:17px;border-top:3px solid #000}.prioritization svg{display:block;width:100%;touch-action:none;user-select:none}.prioritization .frame{display:none}.prioritization .point{fill:#000;stroke:none;pointer-events:none}.prioritization .selector{fill:#fff;stroke:#000;stroke-width:3;pointer-events:none}.prioritization text{font-size:12px;fill:#e9f2ff;font-weight:600}</style></head><body><div id="map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);const muaLayer=L.geoJSON(null,{style:{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}).addTo(map);if(data.boundary){const county={type:'Feature',properties:{},geometry:data.boundary};data.mua.features.forEach(feature=>{try{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}catch(error){console.warn('Unable to clip MUA feature',error)}});L.geoJSON(data.boundary,{style:{color:'#000',weight:3,fillOpacity:0}}).addTo(map)}else if(data.mua.features&&data.mua.features.length)muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{radius:4,color:'#18794e',fillOpacity:.8}).addTo(map).bindPopup('Existing healthcare'));const vans=L.layerGroup().addTo(map),detail=L.control({position:'topleft'});detail.onAdd=()=>{const box=L.DomUtil.create('div','legend');box.id='detail';box.setAttribute('aria-live','polite');return box};detail.addTo(map);const priority=L.control({position:'bottomleft'});priority.onAdd=()=>{const box=L.DomUtil.create('div','prioritization');box.innerHTML='<h2>Prioritization</h2><svg id="triangle" viewBox="0 0 300 270" role="application" aria-label="Policy priority triangle. Drag the white selector to choose the nearest plan."><defs><radialGradient id="coverage-red" gradientUnits="userSpaceOnUse" cx="150" cy="25" r="285"><stop offset="0" stop-color="#f12e22"/><stop offset="1" stop-color="#f12e22" stop-opacity="0"/></radialGradient><radialGradient id="resources-green" gradientUnits="userSpaceOnUse" cx="270" cy="225" r="285"><stop offset="0" stop-color="#4fbe41"/><stop offset="1" stop-color="#4fbe41" stop-opacity="0"/></radialGradient></defs><polygon points="150,25 30,225 270,225" fill="#2931d9"/><polygon points="150,25 30,225 270,225" fill="url(#coverage-red)"/><polygon points="150,25 30,225 270,225" fill="url(#resources-green)"/><path class="frame" d="M150 25 L30 225 L270 225 Z"/><g id="plan-points"></g><circle id="selector" class="selector" r="9"/><text x="150" y="17" text-anchor="middle">Coverage</text><text x="20" y="247">Desert</text><text x="236" y="247">Resources</text></svg><div class="priority-legend" aria-label="Map legend"><div class="legend-row"><span class="legend-icon"><span class="legend-dot"></span></span>Existing healthcare</div><div class="legend-row"><span class="legend-icon"><svg class="legend-pin" viewBox="0 0 24 34" aria-hidden="true"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#a855f7" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg></span>Mobile van</div><div class="legend-row"><span class="legend-icon"><span class="legend-square"></span></span>HRSA MUA/P</div><div class="legend-row"><span class="legend-icon"><span class="legend-line"></span></span>County boundary</div></div>';L.DomEvent.disableClickPropagation(box);L.DomEvent.disableScrollPropagation(box);return box};priority.addTo(map);const svg=document.getElementById('triangle'),pointLayer=document.getElementById('plan-points'),selector=document.getElementById('selector'),detailBox=document.getElementById('detail');let selected=null;const xy=p=>[150*p.coverage+30*p.desert+270*p.resources,25*p.coverage+225*p.desert+225*p.resources];const bounded=(x,y)=>{y=Math.max(25,Math.min(225,y));const fraction=(y-25)/200,left=150-120*fraction,right=150+120*fraction;return[Math.max(left,Math.min(right,x)),y]};function choose(profile){selected=profile;vans.clearLayers();detailBox.textContent='Plan ID: '+profile.id;if(profile.status==='INFEASIBLE')return;profile.sites.forEach(site=>{L.marker([site.lat,site.lon],{icon:pinIcon()}).addTo(vans).bindPopup('Mobile vaccination van: '+site.id);L.circle([site.lat,site.lon],{radius:profile.radius,color:'#175cd3',fillColor:'#175cd3',fillOpacity:.08,weight:1}).addTo(vans)})}function pinIcon(){const icon='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#a855f7" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({className:'van-pin',html:icon,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]})}function moveSelector(event){const rect=svg.getBoundingClientRect(),[x,y]=bounded((event.clientX-rect.left)*300/rect.width,(event.clientY-rect.top)*270/rect.height);selector.setAttribute('cx',x);selector.setAttribute('cy',y);let nearest=data.profiles[0],best=Infinity;data.profiles.forEach(profile=>{const [px,py]=xy(profile),distance=(px-x)**2+(py-y)**2;if(distance<best){best=distance;nearest=profile}});if(nearest!==selected)choose(nearest)}data.profiles.forEach(profile=>{const [x,y]=xy(profile),dot=document.createElementNS('http://www.w3.org/2000/svg','circle');dot.setAttribute('cx',x);dot.setAttribute('cy',y);dot.setAttribute('r',6);dot.setAttribute('class','point');pointLayer.appendChild(dot)});svg.addEventListener('pointerdown',event=>{svg.setPointerCapture(event.pointerId);moveSelector(event)});svg.addEventListener('pointermove',event=>{if(svg.hasPointerCapture(event.pointerId))moveSelector(event)});svg.addEventListener('pointerup',event=>svg.releasePointerCapture(event.pointerId));const initial=xy(data.profiles[0]);selector.setAttribute('cx',initial[0]);selector.setAttribute('cy',initial[1]);choose(data.profiles[0]);</script></body></html>'''
    # SVG radial gradients alpha-composite and mute the mixed colors.  A tiny
    # canvas instead applies the three policy weights directly to RGB values.
    triangle_markup = '<defs><radialGradient id="coverage-red" gradientUnits="userSpaceOnUse" cx="150" cy="25" r="285"><stop offset="0" stop-color="#f12e22"/><stop offset="1" stop-color="#f12e22" stop-opacity="0"/></radialGradient><radialGradient id="resources-green" gradientUnits="userSpaceOnUse" cx="270" cy="225" r="285"><stop offset="0" stop-color="#4fbe41"/><stop offset="1" stop-color="#4fbe41" stop-opacity="0"/></radialGradient></defs><polygon points="150,25 30,225 270,225" fill="#2931d9"/><polygon points="150,25 30,225 270,225" fill="url(#coverage-red)"/><polygon points="150,25 30,225 270,225" fill="url(#resources-green)"/>'
    direct_color_canvas = '<foreignObject x="0" y="0" width="300" height="270" pointer-events="none"><canvas id="triangle-colors" width="300" height="270" style="width:300px;height:270px"></canvas></foreignObject>'
    document = document.replace(triangle_markup, direct_color_canvas).replace(
        "const svg=document.getElementById('triangle'),pointLayer=document.getElementById('plan-points'),selector=document.getElementById('selector'),detailBox=document.getElementById('detail');let selected=null;",
        "const svg=document.getElementById('triangle'),colorCanvas=document.getElementById('triangle-colors'),pointLayer=document.getElementById('plan-points'),selector=document.getElementById('selector'),detailBox=document.getElementById('detail');function drawTriangleColors(){const context=colorCanvas.getContext('2d'),image=context.createImageData(300,270),red=[241,46,34],green=[79,190,65],blue=[41,49,217];for(let y=25;y<=225;y++){const coverage=(225-y)/200,left=150-120*(1-coverage),right=150+120*(1-coverage);for(let x=Math.ceil(left);x<=Math.floor(right);x++){const resources=(x-left)/(right-left)*(1-coverage),desert=1-coverage-resources,index=(y*300+x)*4;[0,1,2].forEach(channel=>image.data[index+channel]=Math.round(red[channel]*coverage+green[channel]*resources+blue[channel]*desert));image.data[index+3]=255}}context.putImageData(image,0,0)}drawTriangleColors();let selected=null;",
    )
    document = document.replace(
        "{icon:pinIcon()}).addTo(vans).bindPopup('Mobile vaccination van: '+site.id)",
        "{icon:pinIcon(site.location_id)}).addTo(vans).bindPopup('Location '+site.location_id)",
    ).replace(
        "function pinIcon(){const icon='<svg width=\"30\" height=\"42\" viewBox=\"0 0 24 34\" xmlns=\"http://www.w3.org/2000/svg\"><path d=\"M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z\" fill=\"#a855f7\" stroke=\"#fff\" stroke-width=\"1.4\"/><circle cx=\"12\" cy=\"12\" r=\"4.2\" fill=\"#fff\"/></svg>';",
        "function pinIcon(number){const icon='<svg width=\"30\" height=\"42\" viewBox=\"0 0 24 34\" xmlns=\"http://www.w3.org/2000/svg\"><path d=\"M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z\" fill=\"#a855f7\" stroke=\"#fff\" stroke-width=\"1.4\"/><circle cx=\"12\" cy=\"12\" r=\"6\" fill=\"#fff\"/><text x=\"12\" y=\"15\" text-anchor=\"middle\" font-family=\"system-ui\" font-size=\"7\" font-weight=\"700\" fill=\"#111\">'+number+'</text></svg>';",
    )
    output.write_text(document.replace("__PAYLOAD__", payload).replace("__LAT__", f"{center[0]:.6f}").replace("__LON__", f"{center[1]:.6f}"), encoding="utf-8")
    themed_document = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ABM uptake flows</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}*{box-sizing:border-box}body{margin:0}#map{height:100vh}.van-pin{background:transparent;border:0}#uptake-controls{position:fixed;z-index:1000;left:16px;top:16px;width:340px;padding:12px;border:1px solid #ffffff20;border-radius:10px;background:#0a1725e8;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px)}.panel-title{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:13px;font-weight:650}.seed-row{display:flex;align-items:center;gap:6px;margin-top:10px;color:#cbd9e7;font-size:12px;font-weight:600}.seed-row select{border:1px solid #ffffff20;border-radius:6px;background:#a855f7;color:#e9f2ff;padding:6px 9px;font:inherit;cursor:pointer}.legend-row{margin-top:10px;padding-top:8px;border-top:1px solid #ffffff20;color:#cbd9e7;font-size:12px;line-height:1.5}.legend-line{display:inline-block;width:17px;border-top:3px solid #175cd3;vertical-align:middle;margin-right:6px}.legend-pin{display:inline-block;width:12px;height:16px;vertical-align:middle;margin-right:6px}</style></head><body><div id="map" aria-label="Synthetic ABM home-to-site uptake flows"></div><section id="uptake-controls" aria-label="ABM uptake flow controls"><div class="panel-title"><span>Simulated uptake flows</span><strong id="flow-count"></strong></div><div class="seed-row"><label for="seed">Simulation run</label><select id="seed"><option value="all">All runs</option></select></div><div class="legend-row"><span class="legend-line"></span>Straight-line home-to-site trips<br><span class="legend-pin"><svg viewBox="0 0 24 34" aria-hidden="true"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg></span>Mobile vaccination sites</div></section><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);const select=document.getElementById('seed'),count=document.getElementById('flow-count'),seeds=[...new Set(data.flows.map(flow=>flow[4]))].sort((a,b)=>a-b);seeds.forEach(seed=>{const option=document.createElement('option');option.value=seed;option.textContent='Run '+seed;select.appendChild(option)});const FlowLayer=L.Layer.extend({onAdd(map){this.map=map;this.canvas=L.DomUtil.create('canvas','leaflet-zoom-animated');map.getPanes().overlayPane.appendChild(this.canvas);map.on('moveend zoomend resize',this.redraw,this);this.redraw()},onRemove(map){map.getPanes().overlayPane.removeChild(this.canvas);map.off('moveend zoomend resize',this.redraw,this)},redraw(){const size=this.map.getSize(),top=this.map.containerPointToLayerPoint([0,0]);this.canvas.width=size.x;this.canvas.height=size.y;L.DomUtil.setPosition(this.canvas,top);const ctx=this.canvas.getContext('2d'),wanted=select.value;ctx.clearRect(0,0,size.x,size.y);ctx.strokeStyle='rgba(23,92,211,.045)';ctx.lineWidth=1;ctx.beginPath();let visible=0;for(const flow of data.flows){if(wanted!=='all'&&String(flow[4])!==wanted)continue;const home=this.map.latLngToContainerPoint([flow[0],flow[1]]),site=this.map.latLngToContainerPoint([flow[2],flow[3]]);ctx.moveTo(home.x,home.y);ctx.lineTo(site.x,site.y);visible++}ctx.stroke();count.textContent=wanted==='all'?'All runs':'Run '+wanted}});const layer=new FlowLayer().addTo(map);select.onchange=()=>layer.redraw();function pinIcon(){const svg='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({className:'van-pin',html:svg,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]})}data.outlets.forEach(site=>L.marker([site.lat,site.lon],{icon:pinIcon()}).addTo(map).bindPopup('Mobile vaccination site: '+site.label));</script></body></html>'''
    return output
    # This legacy template is retained here temporarily for source-history
    # compatibility; the epsilon map continues with its own document below.


def generate_epsilon_triangle_map(
    frontier_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    output_path: str | Path | None = None,
    mua_geojson: str | Path | None = None,
    county_boundary_json: str | Path | None = None,
) -> Path:
    """Write a map controlled by a snapping coverage/desert/resources triangle.

    The frontier must be produced by the fixed ε-constraint triangle optimizer.
    Dragging or clicking in the triangle snaps to one of its recorded profiles.
    """

    frontier, healthcare = Path(frontier_csv), Path(healthcare_csv)
    if not frontier.is_file() or not healthcare.is_file():
        raise FileNotFoundError("Both the epsilon frontier CSV and healthcare CSV are required")
    with frontier.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    with healthcare.open(newline="", encoding="utf-8-sig") as handle:
        health = [row for row in csv.DictReader(handle) if row.get("latitude") and row.get("longitude")]
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        profile_id = row.get("profile_id")
        if profile_id:
            grouped.setdefault(profile_id, []).append(row)
    profiles: list[dict[str, object]] = []
    for profile_id, profile_rows in sorted(grouped.items()):
        common = profile_rows[0]
        try:
            coverage, desert, resources = (float(common[key]) for key in ("coverage_weight", "desert_weight", "resource_weight"))
        except (KeyError, TypeError, ValueError):
            continue
        sites = [
            {"lat": float(row["latitude"]), "lon": float(row["longitude"]), "source_id": row.get("site_id") or ""}
            for row in profile_rows
            if row.get("row_type") in {"mobile_van", "routine_van", "mua_van"} and row.get("latitude") and row.get("longitude")
        ]
        sites.sort(key=lambda site: str(site["source_id"]))
        for location_id, site in enumerate(sites, start=1):
            site["location_id"] = location_id
        try:
            radius_m = float(common.get("radius_km") or 0) * 1000
        except ValueError:
            radius_m = 0
        profiles.append({
            "id": profile_id, "coverage": coverage, "desert": desert, "resources": resources,
            "sites": sites, "radius": radius_m, "selected": int(common.get("mobile_van_count") or len(sites)),
            "covered": common.get("covered_clients") or "0", "total": common.get("total_clients") or "0",
            "desertCovered": common.get("desert_covered_clients") or "0", "desertTotal": common.get("desert_total_clients") or "0",
            "status": common.get("solver_status") or "UNKNOWN", "reason": common.get("infeasibility_reason") or "",
        })
    if not profiles:
        raise ValueError("The frontier CSV has no epsilon triangle profiles")
    points = [{"lat": float(row["latitude"]), "lon": float(row["longitude"])} for row in health]
    for profile in profiles:
        points.extend(profile["sites"])
    if not points:
        raise ValueError("The epsilon frontier and healthcare inventory contain no mappable coordinates")
    center = (sum(point["lat"] for point in points) / len(points), sum(point["lon"] for point in points) / len(points))
    mua_data: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson is not None:
        mua_path = Path(mua_geojson)
        if not mua_path.is_file():
            raise FileNotFoundError(f"MUA GeoJSON was not found: {mua_path}")
        with mua_path.open(encoding="utf-8") as handle:
            mua_data = json.load(handle)
    boundary: object | None = None
    if county_boundary_json is not None:
        boundary_path = Path(county_boundary_json)
        if not boundary_path.is_file():
            raise FileNotFoundError(f"County boundary JSON was not found: {boundary_path}")
        records = json.loads(boundary_path.read_text(encoding="utf-8"))
        if isinstance(records, list) and records and isinstance(records[0], dict):
            boundary = records[0].get("geojson")
    payload = json.dumps({"profiles": profiles, "health": health, "mua": mua_data, "boundary": boundary}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else frontier.with_name(f"{frontier.stem}_triangle_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    return _write_epsilon_triangle_map_html(output, payload, center)
    return output


def generate_optimizer_visualizations(frontier_csv: str | Path, healthcare_csv: str | Path) -> dict[str, object]:
    """Generate the Pareto PNG and all distinct solution maps for a run."""

    chart = generate_pareto_frontier_plot(frontier_csv)
    maps = generate_all_optimizer_maps(frontier_csv, healthcare_csv)
    slider_map = generate_optimizer_slider_map(frontier_csv, healthcare_csv)
    return {"pareto_chart": chart, "maps": maps, "slider_map": slider_map}


def generate_split_fleet_slider_map(split_fleet_dir: str | Path, healthcare_csv: str | Path, *, mua_geojson: str | Path | None = None, county_boundary_json: str | Path | None = None, output_path: str | Path | None = None, budgets: Iterable[int] | None = None) -> Path:
    """Write one slider-controlled map for the requested total-budget solutions."""
    root, healthcare = Path(split_fleet_dir), Path(healthcare_csv)
    requested_budgets = set(budgets) if budgets is not None else None
    with healthcare.open(newline="", encoding="utf-8-sig") as handle: health = [row for row in csv.DictReader(handle) if row.get("longitude") and row.get("latitude")]
    solutions: dict[int, dict[str, object]] = {}
    for folder in root.glob("total_k*"):
        try: budget = int(folder.name.removeprefix("total_k"))
        except ValueError: continue
        if requested_budgets is not None and budget not in requested_budgets:
            continue
        def rows(name: str) -> list[dict[str, str]]:
            path = folder / name
            if not path.is_file(): return []
            with path.open(newline="", encoding="utf-8-sig") as handle: return list(csv.DictReader(handle))
        routine, mua = rows("routine_van_solution.csv"), rows("mua_van_solution.csv")
        def sites(rows: list[dict[str, str]]) -> list[dict[str, object]]:
            return [{"lat": float(row["latitude"]), "lon": float(row["longitude"]), "id": row.get("site_id", ""), "radius": float(row.get("radius_km") or 0) * 1000} for row in rows if row.get("latitude") and row.get("longitude")]
        routine_sites, mua_sites = sites(routine), sites(mua)
        # Ignore a folder left behind by an interrupted optimization rather than
        # presenting an empty budget as a valid slider choice.
        if routine_sites or mua_sites:
            solutions[budget] = {"routine": routine_sites, "mua": mua_sites}
    if not solutions: raise ValueError(f"No total_k* split-fleet solutions found in {root}")
    mua_data: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson and Path(mua_geojson).is_file(): mua_data = json.loads(Path(mua_geojson).read_text(encoding="utf-8"))
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records and isinstance(records[0], dict):
            boundary = records[0].get("geojson")
    all_points = [{"lat": float(row["latitude"]), "lon": float(row["longitude"])} for row in health]
    for value in solutions.values(): all_points.extend(value["routine"] + value["mua"])
    if not all_points: raise ValueError("No mappable healthcare or van locations")
    center = (sum(p["lat"] for p in all_points) / len(all_points), sum(p["lon"] for p in all_points) / len(all_points))
    payload = json.dumps({"solutions": solutions, "health": health, "mua": mua_data, "boundary": boundary}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else root / "split_fleet_map.html"; output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Split-fleet mobile vans</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#controls{{height:58px;padding:8px 16px;box-sizing:border-box;background:#fff;position:relative;z-index:2}}#map{{height:calc(100vh - 58px)}}.van-pin{{background:transparent;border:0}}.legend{{background:#fff;padding:8px}}</style></head><body><div id="controls"><b>Total fleet budget: <span id="value"></span></b><input id="slider" type="range" min="0" max="{len(solutions)-1}" value="0" step="1" style="width:280px"></div><div id="map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data={payload},ks=Object.keys(data.solutions).map(Number).sort((a,b)=>a-b),map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);const muaLayer=L.geoJSON(null,{{style:{{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}}}).addTo(map);if(data.boundary){{const county={{type:'Feature',properties:{{}},geometry:data.boundary}};data.mua.features.forEach(feature=>{{try{{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}}catch(error){{console.warn('Unable to clip MUA feature',error)}}}});L.geoJSON(data.boundary,{{style:{{color:'#000',weight:3,fillOpacity:0}}}}).addTo(map)}}else muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{{radius:4,color:'#18794e',fillOpacity:.8}}).addTo(map).bindPopup('Existing healthcare'));const vans=L.layerGroup().addTo(map),s=document.getElementById('slider'),v=document.getElementById('value');function pinIcon(color){{const svg='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="'+color+'" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({{className:'van-pin',html:svg,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]}})}}function draw(){{v.textContent='k='+ks[s.value];vans.clearLayers();const z=data.solutions[ks[s.value]];z.routine.forEach(x=>L.marker([x.lat,x.lon],{{icon:pinIcon('#175cd3')}}).addTo(vans).bindPopup('Routine van: '+x.id));z.mua.forEach(x=>L.marker([x.lat,x.lon],{{icon:pinIcon('#c21f30')}}).addTo(vans).bindPopup('MUA van: '+x.id))}}s.oninput=draw;draw();const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const d=L.DomUtil.create('div','legend');d.innerHTML='Purple: MUA/P within county<br>Black: county boundary<br>Green: healthcare<br>Blue pin: routine van<br>Red pin: MUA van';return d}};legend.addTo(map);</script></body></html>''',encoding="utf-8")
    return output


def generate_abm_uptake_map(
    events_csv: str | Path,
    summary_json: str | Path,
    *,
    mua_geojson: str | Path | None = None,
    county_boundary_json: str | Path | None = None,
    output_path: str | Path | None = None,
) -> Path:
    """Render every simulated home-to-site uptake trip as a straight canvas line."""

    events_path, summary_path = Path(events_csv), Path(summary_json)
    if not events_path.is_file() or not summary_path.is_file():
        raise FileNotFoundError("Both ABM events CSV and uptake summary JSON are required")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records:
            boundary = records[0].get("geojson")
    mua_data: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson and Path(mua_geojson).is_file():
        mua_data = json.loads(Path(mua_geojson).read_text(encoding="utf-8"))
    outlets = {
        str(item.get("outlet_id")): (float(item["latitude"]), float(item["longitude"]), str(item.get("label") or "Unnamed MUA parking site"))
        for item in summary.get("outlets", []) if item.get("outlet_id") and item.get("latitude") is not None and item.get("longitude") is not None
    }
    # Match the selected-candidate convention: location IDs are one-based and
    # ordered by the stable internal site key.  The raw key stays out of the UI.
    outlet_items = sorted(outlets.items())
    outlet_index = {outlet_id: index for index, (outlet_id, _) in enumerate(outlet_items)}
    flows: list[list[float | int]] = []
    with events_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            outlet_id = (row.get("outlet_id") or "").strip()
            destination = outlets.get(outlet_id)
            if row.get("outcome") != "dedicated_trip" or destination is None:
                continue
            try:
                flows.append([float(row["home_latitude"]), float(row["home_longitude"]), destination[0], destination[1], int(row["seed"]), outlet_index[outlet_id]])
            except (KeyError, TypeError, ValueError):
                continue
    if not flows:
        raise ValueError("ABM events contain no mappable home-to-site uptake trips; rerun the ABM with home coordinates.")
    points = [(flow[0], flow[1]) for flow in flows] + [(item[0], item[1]) for item in outlets.values()]
    center = (sum(point[0] for point in points) / len(points), sum(point[1] for point in points) / len(points))
    payload = json.dumps({"flows": flows, "outlets": [{"lat": value[0], "lon": value[1], "label": f"Location {index + 1}", "location_id": index + 1, "index": index} for index, (_, value) in enumerate(outlet_items)], "mua": mua_data, "boundary": boundary}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else events_path.with_name("vaccination_uptake_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ABM uptake flows</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#controls{{padding:8px 16px;background:#fff;position:relative;z-index:2}}#map{{height:calc(100vh - 58px);min-height:480px}}.site{{background:transparent;border:0}}</style></head><body><div id="controls"><strong>Simulated home-to-site uptake flows</strong> <label>Seed <select id="seed"><option value="all">All runs</option></select></label></div><div id="map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>const data={payload},map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);const select=document.getElementById('seed'),seeds=[...new Set(data.flows.map(f=>f[4]))].sort((a,b)=>a-b);seeds.forEach(seed=>{{const o=document.createElement('option');o.value=seed;o.textContent='Run '+seed;select.appendChild(o)}});const FlowLayer=L.Layer.extend({{onAdd(map){{this.map=map;this.canvas=L.DomUtil.create('canvas','leaflet-zoom-animated');map.getPanes().overlayPane.appendChild(this.canvas);map.on('moveend zoomend resize',this.redraw,this);this.redraw()}},onRemove(map){{map.getPanes().overlayPane.removeChild(this.canvas);map.off('moveend zoomend resize',this.redraw,this)}},redraw(){{const size=this.map.getSize(),top=this.map.containerPointToLayerPoint([0,0]);this.canvas.width=size.x;this.canvas.height=size.y;L.DomUtil.setPosition(this.canvas,top);const ctx=this.canvas.getContext('2d'),wanted=select.value;ctx.clearRect(0,0,size.x,size.y);ctx.strokeStyle='rgba(23,92,211,.035)';ctx.lineWidth=1;ctx.beginPath();for(const f of data.flows){{if(wanted!=='all'&&String(f[4])!==wanted)continue;const a=this.map.latLngToContainerPoint([f[0],f[1]]),b=this.map.latLngToContainerPoint([f[2],f[3]]);ctx.moveTo(a.x,a.y);ctx.lineTo(b.x,b.y)}}ctx.stroke()}}}});const layer=new FlowLayer().addTo(map);select.onchange=()=>layer.redraw();data.outlets.forEach(site=>{{const icon=L.divIcon({{className:'site',html:'<svg width="24" height="34" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#b42318" stroke="#fff" stroke-width="1.4"/></svg>',iconSize:[24,34],iconAnchor:[12,34]}});L.marker([site.lat,site.lon],{{icon}}).addTo(map).bindPopup(site.label)}});const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const box=L.DomUtil.create('div');box.style.cssText='background:#fff;padding:8px';box.textContent='Blue lines: simulated home-to-site trips · Red pins: selected sites';return box}};legend.addTo(map);</script></body></html>''', encoding="utf-8")
    document = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ABM uptake flows</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{margin:0;font-family:system-ui}#map{height:100vh}.van-pin{background:transparent;border:0}.legend{background:#fff;padding:8px;line-height:1.35}.uptake-controls select{margin-left:4px}</style></head><body><div id="map" aria-label="Synthetic ABM home-to-site uptake flows"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script>const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);const control=L.control({position:'bottomleft'});control.onAdd=()=>{const box=L.DomUtil.create('div','legend uptake-controls');box.innerHTML='<b>Simulated home-to-site uptake</b><br><label>Seed <select id="seed"><option value="all">All runs</option></select></label><br><small>Blue lines: uptake trips<br>Blue pins: mobile vaccination sites</small>';L.DomEvent.disableClickPropagation(box);L.DomEvent.disableScrollPropagation(box);return box};control.addTo(map);const select=document.getElementById('seed'),seeds=[...new Set(data.flows.map(f=>f[4]))].sort((a,b)=>a-b);seeds.forEach(seed=>{const option=document.createElement('option');option.value=seed;option.textContent='Run '+seed;select.appendChild(option)});const FlowLayer=L.Layer.extend({onAdd(map){this.map=map;this.canvas=L.DomUtil.create('canvas','leaflet-zoom-animated');map.getPanes().overlayPane.appendChild(this.canvas);map.on('moveend zoomend resize',this.redraw,this);this.redraw()},onRemove(map){map.getPanes().overlayPane.removeChild(this.canvas);map.off('moveend zoomend resize',this.redraw,this)},redraw(){const size=this.map.getSize(),top=this.map.containerPointToLayerPoint([0,0]);this.canvas.width=size.x;this.canvas.height=size.y;L.DomUtil.setPosition(this.canvas,top);const ctx=this.canvas.getContext('2d'),wanted=select.value;ctx.clearRect(0,0,size.x,size.y);ctx.strokeStyle='rgba(23,92,211,.035)';ctx.lineWidth=1;ctx.beginPath();for(const flow of data.flows){if(wanted!=='all'&&String(flow[4])!==wanted)continue;const home=this.map.latLngToContainerPoint([flow[0],flow[1]]),site=this.map.latLngToContainerPoint([flow[2],flow[3]]);ctx.moveTo(home.x,home.y);ctx.lineTo(site.x,site.y)}ctx.stroke()}});const layer=new FlowLayer().addTo(map);select.onchange=()=>layer.redraw();function pinIcon(){const svg='<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg>';return L.divIcon({className:'van-pin',html:svg,iconSize:[30,42],iconAnchor:[15,42],popupAnchor:[0,-38]})}data.outlets.forEach(site=>L.marker([site.lat,site.lon],{icon:pinIcon()}).addTo(map).bindPopup('Mobile vaccination site: '+site.label));</script></body></html>'''
    output.write_text(document.replace("__PAYLOAD__", payload).replace("__LAT__", f"{center[0]:.6f}").replace("__LON__", f"{center[1]:.6f}"), encoding="utf-8")
    document = r'''<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ABM uptake flows</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}*{box-sizing:border-box}body{margin:0}#map{height:100vh}
#animation-controls{position:fixed;z-index:1000;left:16px;bottom:76px;width:340px;padding:12px;border:1px solid #ffffff20;border-radius:10px;background:#0a1725e8;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px)}.timeline-top{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:13px;font-weight:650}.timeline-buttons{display:flex;align-items:center;gap:5px;margin-top:9px}.timeline-buttons button,.timeline-buttons select{border:1px solid #ffffff20;border-radius:6px;background:#a855f7;color:#e9f2ff;padding:6px 9px;font:inherit;cursor:pointer}.stop-marker{background:transparent;border:0}.legend{background:#0a1725e8;color:#e9f2ff;padding:8px;border:1px solid #ffffff20;border-radius:10px;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px);line-height:1.35}
</style></head><body>
<div id="map" aria-label="Synthetic ABM home-to-site uptake flows"></div>
<section id="animation-controls" aria-label="Uptake controls"><div class="timeline-top"><span>Simulated home-to-site uptake</span><strong id="flow-count">All runs</strong></div><div class="timeline-buttons"><select id="seed" aria-label="Simulation seed"><option value="all">All runs</option></select></div></section>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>
const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10),colors=['#175cd3','#c4320a','#7a3e9d','#087443','#b42318','#026aa2'];
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);
const muaLayer=L.geoJSON(null,{style:{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}).addTo(map);if(data.boundary){const county={type:'Feature',properties:{},geometry:data.boundary};data.mua.features.forEach(feature=>{try{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}catch(error){console.warn('Unable to clip MUA feature',error)}});L.geoJSON(data.boundary,{style:{color:'#000',weight:3,fillOpacity:0}}).addTo(map)}else muaLayer.addData(data.mua);
const select=document.querySelector('#seed'),flowCount=document.querySelector('#flow-count'),seeds=[...new Set(data.flows.map(flow=>flow[4]))].sort((a,b)=>a-b);seeds.forEach(seed=>{const option=document.createElement('option');option.value=seed;option.textContent='Run '+seed;select.appendChild(option)});
const FlowLayer=L.Layer.extend({onAdd(map){this.map=map;this.canvas=L.DomUtil.create('canvas','leaflet-zoom-animated');map.getPanes().overlayPane.appendChild(this.canvas);map.on('moveend zoomend resize',this.redraw,this);this.redraw()},onRemove(map){map.getPanes().overlayPane.removeChild(this.canvas);map.off('moveend zoomend resize',this.redraw,this)},redraw(){const size=this.map.getSize(),top=this.map.containerPointToLayerPoint([0,0]),wanted=select.value,visible=data.flows.filter(flow=>wanted==='all'||String(flow[4])===wanted);this.canvas.width=size.x;this.canvas.height=size.y;L.DomUtil.setPosition(this.canvas,top);const ctx=this.canvas.getContext('2d');ctx.clearRect(0,0,size.x,size.y);colors.forEach((color,index)=>{ctx.strokeStyle=color;ctx.globalAlpha=.035;ctx.lineWidth=1;ctx.beginPath();visible.forEach(flow=>{if(flow[5]%colors.length!==index) return;const home=this.map.latLngToContainerPoint([flow[0],flow[1]]),site=this.map.latLngToContainerPoint([flow[2],flow[3]]);ctx.moveTo(home.x,home.y);ctx.lineTo(site.x,site.y)});ctx.stroke()});ctx.globalAlpha=1;flowCount.textContent=wanted==='all'?'All runs':'Run '+wanted}});const layer=new FlowLayer().addTo(map);select.onchange=()=>layer.redraw();
function numberedPin(number,color){return L.divIcon({className:'stop-marker',iconSize:[30,42],iconAnchor:[15,42],html:`<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${color}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700">${number}</text></svg>`})}
data.outlets.forEach(site=>L.marker([site.lat,site.lon],{icon:numberedPin(site.location_id,colors[site.index%colors.length])}).addTo(map).bindPopup('Mobile vaccination site: '+site.label));
const legend=L.control({position:'bottomleft'});legend.onAdd=()=>{const box=L.DomUtil.create('div','legend');box.innerHTML='Straight-line simulated home-to-site trips<br>Markers use the route-map site palette<br>Purple: MUA/P within county<br>Black: county boundary';L.DomEvent.disableClickPropagation(box);L.DomEvent.disableScrollPropagation(box);return box};legend.addTo(map);
</script></body></html>'''
    output.write_text(document.replace("__PAYLOAD__", payload).replace("__LAT__", f"{center[0]:.6f}").replace("__LON__", f"{center[1]:.6f}"), encoding="utf-8")
    return output


def generate_straight_line_mobility_webgl_map(
    trip_legs_csv: str | Path,
    population_sample_csv: str | Path,
    poi_csv: str | Path,
    *,
    county_boundary_json: str | Path | None = None,
    output_path: str | Path | None = None,
    sample_size: int = 1_000,
) -> Path:
    """Animate a prepared mobility sample between scheduled destinations in straight lines."""

    legs_path, sample_path, pois_path = Path(trip_legs_csv), Path(population_sample_csv), Path(poi_csv)
    if not all(path.is_file() for path in (legs_path, sample_path, pois_path)):
        raise FileNotFoundError("Weekly trip legs, population sample, and POI catalog are required")
    homes: dict[str, tuple[float, float]] = {}
    agent_order: list[str] = []
    with sample_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            agent_id = (row.get("agent_id") or "").strip()
            try:
                homes[agent_id] = (float(row["home_longitude"]), float(row["home_latitude"]))
            except (KeyError, TypeError, ValueError):
                continue
            agent_order.append(agent_id)
    selected_agents = set(agent_order[:sample_size])
    if not selected_agents:
        raise ValueError("The weekly population sample has no mappable home coordinates")
    pois: dict[str, tuple[float, float]] = {}
    with pois_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            try:
                pois[row["poi_id"]] = (float(row["longitude"]), float(row["latitude"]))
            except (KeyError, TypeError, ValueError):
                continue

    def coordinates(agent_id: str, poi_id: str) -> tuple[float, float] | None:
        return homes.get(agent_id) if poi_id.startswith("home:") else pois.get(poi_id)

    paths: dict[str, list[list[float | str]]] = {agent_id: [] for agent_id in selected_agents}
    with legs_path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            agent_id = (row.get("agent_id") or "").strip()
            if agent_id not in selected_agents:
                continue
            origin = coordinates(agent_id, row.get("origin_poi_id") or "")
            destination = coordinates(agent_id, row.get("destination_poi_id") or "")
            try:
                start = int(float(row.get("day_index") or 0)) * 1440 + int(float(row["departure_minute"]))
                end = int(float(row.get("day_index") or 0)) * 1440 + int(float(row["arrival_minute"]))
            except (KeyError, TypeError, ValueError):
                continue
            if origin is None or destination is None:
                continue
            paths[agent_id].append([start, origin[0], origin[1], row.get("origin_category") or "home"])
            paths[agent_id].append([max(start + 1, end), destination[0], destination[1], row.get("destination_category") or "destination"])
    agents: list[list[object]] = []
    points: list[tuple[float, float]] = []
    for agent_id in agent_order:
        if agent_id not in selected_agents:
            continue
        events = sorted(paths[agent_id], key=lambda item: float(item[0]))
        if len(events) < 2:
            continue
        agents.append([agent_id, events])
        points.extend((float(event[2]), float(event[1])) for event in events)
    if not agents:
        raise ValueError("The prepared weekly trip legs contain no mappable straight-line movements")
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records:
            boundary = records[0].get("geojson")
    center = (sum(latitude for latitude, _ in points) / len(points), sum(longitude for _, longitude in points) / len(points))
    payload = json.dumps({"agents": agents, "boundary": boundary, "scheduled_agents": len(selected_agents)}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else legs_path.with_name("weekly_mobility_webgl.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload_file = output.with_name(f"{output.stem}_data.js")
    # Loading the multi-megabyte schedule from a sibling script keeps the HTML
    # shell responsive while a local file:// viewer parses the payload.
    payload_file.write_text(f"window.__weeklyMobilityData={payload};", encoding="utf-8")
    reference_assets = Path(__file__).resolve().parents[2] / "output" / "Hinds_County_MS_need_abm"
    asset_names = ("deck.gl-8.9.36.min.js", "maplibre-gl-4.7.1.css", "maplibre-gl-4.7.1.js")
    for asset_name in asset_names:
        source, destination = reference_assets / asset_name, output.parent / asset_name
        if source.is_file() and not destination.is_file():
            shutil.copy2(source, destination)
    document = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Weekly mobility map</title><style>:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}html,body,#map{height:100%;margin:0}#map{display:block;width:100%;height:100%;background:#07111d;cursor:grab}#map.dragging{cursor:grabbing}#status,#controls,#legend{position:absolute;z-index:1;background:#0a1725e8;border:1px solid #ffffff20;border-radius:10px;box-shadow:0 8px 30px #0008;padding:10px}#status{top:16px;left:16px;font-weight:650}#controls{bottom:16px;left:16px;display:flex;align-items:center;gap:8px}#legend{right:16px;bottom:16px;color:#cbd9e7;font-size:12px;line-height:1.55}button{border:0;border-radius:6px;background:#a855f7;color:#fff;padding:7px 10px;font:inherit;font-weight:650;cursor:pointer}input{accent-color:#a855f7}.dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}</style></head><body><canvas id="map" aria-label="Pannable and scroll-zoomable weekly mobility map"></canvas><div id="status">Loading scheduled mobility…</div><div id="controls"><button id="play">Pause</button><button id="restart">Restart</button><label>Speed <input id="speed" type="range" min=".25" max="4" step=".25" value="1"></label><label>Dot size <input id="dot" type="range" min="1" max="12" value="3"></label></div><div id="legend"><b>Weekly mobility activity</b><br><span class="dot" style="background:#2563eb"></span>Home <span class="dot" style="background:#f59e0b"></span>Work/school<br><span class="dot" style="background:#16a34a"></span>Errands <span class="dot" style="background:#dc2626"></span>Recreation/restaurant<br>Drag to pan · scroll to zoom · black: county boundary</div><script src="__PAYLOAD_SCRIPT__"></script><script>const status=document.querySelector('#status'),data=window.__weeklyMobilityData;if(!data){status.textContent='Could not load the local mobility schedule.'}else{const canvas=document.querySelector('#map'),ctx=canvas.getContext('2d'),speed=document.querySelector('#speed'),dot=document.querySelector('#dot'),play=document.querySelector('#play'),events=data.agents.flatMap(a=>a[1]);let running=true,started=performance.now(),paused=0,zoom=10,drag=null;const merc=(lon,lat,z=zoom)=>{const s=256*2**z,x=(lon+180)/360*s,y=(1-Math.log(Math.tan(Math.PI/4+lat*Math.PI/360))/Math.PI)/2*s;return[x,y]},first=events[0],center=merc(first[1],first[2]),color=category=>category==='home'?'#2563eb':/work|school/.test(category)?'#f59e0b':/recreation|restaurant/.test(category)?'#dc2626':'#16a34a',tiles=new Map;function position(agent,minute){const e=agent[1];if(minute<=e[0][0])return[e[0][1],e[0][2],e[0][3]];for(let i=1;i<e.length;i++){const a=e[i-1],b=e[i];if(minute<=b[0]){const f=Math.max(0,Math.min(1,(minute-a[0])/Math.max(1,b[0]-a[0])));return[a[1]+(b[1]-a[1])*f,a[2]+(b[2]-a[2])*f,b[3]]}}const last=e[e.length-1];return[last[1],last[2],last[3]]}function point(lon,lat,w,h){const p=merc(lon,lat),c=mercCenter();return[p[0]-c[0]+w/2,p[1]-c[1]+h/2]}function mercCenter(){return center}function tile(x,y,z){const n=2**z,key=`${z}/${x}/${y}`;if(!tiles.has(key)){const image=new Image();image.crossOrigin='anonymous';image.src=`https://${['a','b','c'][(x+y+n)%3]}.tile.openstreetmap.org/${z}/${(x%n+n)%n}/${y}.png`;image.onload=()=>draw(performance.now());tiles.set(key,image)}return tiles.get(key)}function boundary(coords,w,h){if(!Array.isArray(coords))return;if(typeof coords[0]==='number')return; if(typeof coords[0][0]==='number'){ctx.beginPath();coords.forEach((p,i)=>{const q=point(p[0],p[1],w,h);i?ctx.lineTo(...q):ctx.moveTo(...q)});ctx.stroke()}else coords.forEach(c=>boundary(c,w,h))}function resize(){const r=canvas.getBoundingClientRect(),d=devicePixelRatio;canvas.width=r.width*d;canvas.height=r.height*d;ctx.setTransform(d,0,0,d,0,0)}addEventListener('resize',resize);resize();function draw(now){const r=canvas.getBoundingClientRect(),w=r.width,h=r.height,c=mercCenter(),tileMinX=Math.floor((c[0]-w/2)/256),tileMaxX=Math.floor((c[0]+w/2)/256),tileMinY=Math.max(0,Math.floor((c[1]-h/2)/256)),tileMaxY=Math.min(2**zoom-1,Math.floor((c[1]+h/2)/256));ctx.fillStyle='#d9e5ea';ctx.fillRect(0,0,w,h);for(let y=tileMinY;y<=tileMaxY;y++)for(let x=tileMinX;x<=tileMaxX;x++){const image=tile(x,y,zoom);if(image.complete&&image.naturalWidth)ctx.drawImage(image,x*256-c[0]+w/2,y*256-c[1]+h/2,256,256)}ctx.strokeStyle='#111';ctx.lineWidth=2;const geometry=data.boundary; if(geometry)boundary(geometry.coordinates,w,h);const elapsed=running?paused+(now-started)*Number(speed.value):paused,minute=(elapsed%60000)/60000*10080;for(const agent of data.agents){const p=position(agent,minute),q=point(p[0],p[1],w,h);ctx.fillStyle=color(p[2]);ctx.beginPath();ctx.arc(q[0],q[1],Number(dot.value),0,Math.PI*2);ctx.fill()}requestAnimationFrame(draw)}canvas.addEventListener('pointerdown',e=>{drag=[e.clientX,e.clientY];canvas.setPointerCapture(e.pointerId);canvas.classList.add('dragging')});canvas.addEventListener('pointermove',e=>{if(!drag)return;const dx=e.clientX-drag[0],dy=e.clientY-drag[1];center[0]-=dx;center[1]-=dy;drag=[e.clientX,e.clientY]});canvas.addEventListener('pointerup',()=>{drag=null;canvas.classList.remove('dragging')});canvas.addEventListener('wheel',e=>{e.preventDefault();const old=zoom;zoom=Math.max(7,Math.min(15,zoom+(e.deltaY<0?1:-1)));if(zoom!==old){const factor=2**(zoom-old);center[0]*=factor;center[1]*=factor}}, {passive:false});play.onclick=()=>{if(running){paused+=(performance.now()-started)*Number(speed.value);running=false;play.textContent='Play'}else{started=performance.now();running=true;play.textContent='Pause'}};document.querySelector('#restart').onclick=()=>{paused=0;started=performance.now();running=true;play.textContent='Pause'};status.textContent=`Animating ${data.agents.length.toLocaleString()} representative scheduled agents`;requestAnimationFrame(draw)}</script></body></html>'''
    output.write_text(document.replace("__PAYLOAD_SCRIPT__", payload_file.name), encoding="utf-8")
    return output


def generate_vaccination_route_map(
    schedule_json: str | Path,
    road_edges_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    mua_geojson: str | Path | None = None,
    county_boundary_json: str | Path | None = None,
    output_path: str | Path | None = None,
    location_ids: Mapping[str, int] | None = None,
) -> Path:
    """Write a static Leaflet map of scheduled vans over A*-derived road paths.

    Each route leg follows the ordered OSM nodes returned by
    :class:`vaxim.routing.RoadGraph`; a disconnected directed edge raises
    ``NoPathError`` instead of silently drawing a straight line.
    """

    schedule_path, edge_path, healthcare_path = Path(schedule_json), Path(road_edges_csv), Path(healthcare_csv)
    for path, label in ((schedule_path, "schedule JSON"), (edge_path, "road edge CSV"), (healthcare_path, "healthcare CSV")):
        if not path.is_file():
            raise FileNotFoundError(f"{label} was not found: {path}")
    try:
        schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse schedule JSON: {schedule_path}") from exc
    trips = schedule.get("trips") if isinstance(schedule, dict) else None
    if not isinstance(trips, list) or not trips:
        raise ValueError("schedule JSON contains no trips")
    if location_ids is None:
        raw_site_ids = {
            str(stop.get("stop_id", "")).removeprefix("stop:").split("#", 1)[0]
            for trip in trips if isinstance(trip, dict)
            for stop in (trip.get("stops") or []) if isinstance(stop, dict)
        }
        location_ids = {site_id: index for index, site_id in enumerate(sorted(raw_site_ids), start=1)}
    with healthcare_path.open(newline="", encoding="utf-8-sig") as handle:
        healthcare = [row for row in csv.DictReader(handle) if row.get("latitude") and row.get("longitude")]
    depots: dict[str, tuple[float, float]] = {}
    for row in healthcare:
        source_id = (row.get("source_id") or "").strip()
        if source_id:
            depots[f"depot:{source_id}"] = (float(row["latitude"]), float(row["longitude"]))
    ordered_trips = sorted(
        trips,
        key=lambda item: (
            str(item.get("date", "")),
            str(item.get("van_id", "")),
            int(item.get("trip_number", 0)),
        ),
    )
    def show_route_progress(completed: int) -> None:
        """Report to the workspace UI, or retain the CLI's in-place bar."""

        total = len(ordered_trips)
        if report_progress("Routes", completed, total):
            return
        filled = round(24 * completed / total) if total else 24
        print(
            f"    Routes: [{'#' * filled}{'-' * (24 - filled)}] {completed}/{total}",
            end="\r",
            flush=True,
        )

    show_route_progress(0)
    graph = load_road_graph(edge_path)
    routes: dict[str, dict[str, object]] = {}
    day_dates = sorted({str(trip.get("date", "")) for trip in trips if isinstance(trip, dict)})
    day_indices = {date: index for index, date in enumerate(day_dates)}
    day_clocks: dict[tuple[str, str], float] = {}
    all_points: list[dict[str, float]] = []
    for trip_index, raw_trip in enumerate(ordered_trips, 1):
        if not isinstance(raw_trip, dict):
            raise ValueError("schedule JSON trips must be objects")
        van_id, depot_id = str(raw_trip.get("van_id", "")), str(raw_trip.get("depot_id", ""))
        if not van_id or depot_id not in depots:
            raise ValueError(f"Trip has no usable van/depot reference: {raw_trip!r}")
        date = str(raw_trip.get("date", ""))
        stops = raw_trip.get("stops")
        if not isinstance(stops, list) or not stops:
            show_route_progress(trip_index)
            continue
        route = routes.setdefault(
            van_id,
            {"van_id": van_id, "segments": [], "stops": [], "trips": [], "animation": [], "last_depot_id": None},
        )
        visit_stops: list[dict[str, object]] = []
        for stop in stops:
            if not isinstance(stop, dict):
                raise ValueError(f"Trip for {van_id} contains an invalid stop")
            try:
                source_id = str(stop["stop_id"]).removeprefix("stop:").split("#", 1)[0]
                location_id = location_ids.get(source_id)
                if location_id is None:
                    raise ValueError(f"Stop {source_id!r} has no selected-candidate location ID")
                visit_stops.append({
                    "id": f"Location {location_id}", "location_id": location_id,
                    "lat": float(stop["latitude"]), "lon": float(stop["longitude"]),
                    "doses": int(stop.get("doses_delivered", 0)), "service_minutes": int(stop.get("service_minutes", 0)),
                })
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Trip for {van_id} contains an invalid stop") from exc
        # A van may refill at a different depot before its next trip.  Include
        # that repositioning leg so the displayed route is continuous in the
        # same order as the van's schedule.
        previous_depot_id = route["last_depot_id"]
        reposition_path: list[list[float]] | None = None
        reposition_meters = 0.0
        if isinstance(previous_depot_id, str) and previous_depot_id != depot_id:
            origin, destination = depots[previous_depot_id], depots[depot_id]
            try:
                node_ids, reposition_meters = graph.shortest_path(origin, destination)
            except NoPathError as exc:
                raise NoPathError(
                    f"{van_id} has no directed A* repositioning path from {origin} to {destination}"
                ) from exc
            reposition_path = [[graph.nodes[node_id][0], graph.nodes[node_id][1]] for node_id in node_ids]
            route["segments"].append(reposition_path)

        points = [depots[depot_id], *((stop["lat"], stop["lon"]) for stop in visit_stops), depots[depot_id]]
        trip_paths: list[tuple[list[list[float]], float]] = []
        for origin, destination in zip(points, points[1:]):
            try:
                node_ids, meters = graph.shortest_path(origin, destination)
            except NoPathError as exc:
                raise NoPathError(f"{van_id} has no directed A* path from {origin} to {destination}") from exc
            path = [[graph.nodes[node_id][0], graph.nodes[node_id][1]] for node_id in node_ids]
            route["segments"].append(path)
            trip_paths.append((path, meters))
        route["stops"].append({
            "id": depot_id, "lat": depots[depot_id][0], "lon": depots[depot_id][1],
            "number": 0, "kind": "depot_start", "day": day_indices[date],
        })
        for stop in visit_stops:
            route["stops"].append({**stop, "number": stop["location_id"], "day": day_indices[date]})
            all_points.append({"lat": stop["lat"], "lon": stop["lon"]})

        clock_key = (van_id, date)
        first_trip_of_day = clock_key not in day_clocks
        clock = day_clocks.setdefault(clock_key, 8 * 60.0)
        if first_trip_of_day:
            parked_depot_id = previous_depot_id if isinstance(previous_depot_id, str) else depot_id
            parked_stop = next(
                (stop for stop in reversed(route["stops"]) if stop["id"] == parked_depot_id),
                route["stops"][0],
            )
            route["animation"].append({
                "day": day_indices[date], "start": 0, "end": clock,
                "kind": "dwell", "lat": parked_stop["lat"], "lon": parked_stop["lon"],
                "number": parked_stop["number"], "stop_id": parked_depot_id, "at_depot": True,
            })
        total_meters = sum(meters for _path, meters in trip_paths)
        travel_minutes = float(raw_trip.get("travel_minutes", 0))
        if reposition_path is not None:
            reposition_minutes = max(
                1.0,
                travel_minutes * reposition_meters / max(total_meters, 1.0),
            )
            route["animation"].append({
                "day": day_indices[date], "start": clock,
                "end": clock + reposition_minutes, "kind": "reposition",
                "path": reposition_path,
            })
            clock += reposition_minutes
        for leg_index, (path, meters) in enumerate(trip_paths):
            duration = travel_minutes * (meters / total_meters) if total_meters else travel_minutes / len(trip_paths)
            route["animation"].append({
                "day": day_indices[date], "start": clock, "end": clock + duration,
                "kind": "travel", "path": path,
            })
            clock += duration
            if leg_index < len(visit_stops):
                stop = visit_stops[leg_index]
                dwell = float(stop["service_minutes"])
                route["animation"].append({
                    "day": day_indices[date], "start": clock, "end": clock + dwell,
                    "kind": "dwell", "lat": stop["lat"], "lon": stop["lon"],
                    "number": stop["location_id"], "stop_id": stop["id"],
                })
                clock += dwell
        day_clocks[clock_key] = clock
        route["trips"].append({
            "date": str(raw_trip.get("date", "")), "trip_number": int(raw_trip.get("trip_number", 0)),
            "depot_id": depot_id, "depot_lat": depots[depot_id][0], "depot_lon": depots[depot_id][1],
            "stops": visit_stops,
            "travel_minutes": int(raw_trip.get("travel_minutes", 0)), "service_minutes": int(raw_trip.get("service_minutes", 0)),
        })
        route["stops"].append({
            "id": depot_id, "lat": depots[depot_id][0], "lon": depots[depot_id][1],
            "number": 0, "kind": "depot_return", "day": day_indices[date],
        })
        route["last_depot_id"] = depot_id
        all_points.append({"lat": depots[depot_id][0], "lon": depots[depot_id][1]})
        show_route_progress(trip_index)
    if not routes:
        raise ValueError("schedule JSON has no trips with stops")
    # Fill each midnight-to-midnight day so every van remains visible and
    # parked at a depot outside its scheduled travel and service windows.
    for route in routes.values():
        route_stops = route["stops"]
        assert isinstance(route_stops, list)
        animation = route["animation"]
        assert isinstance(animation, list)
        for day_index in range(len(day_dates)):
            day_events = [event for event in animation if event["day"] == day_index]
            if not day_events:
                prior_stops = [
                    stop for stop in route_stops if int(stop["day"]) <= day_index
                ]
                home_stop = prior_stops[-1] if prior_stops else route_stops[0]
                animation.append({
                    "day": day_index, "start": 0, "end": 1440, "kind": "dwell",
                    "lat": home_stop["lat"], "lon": home_stop["lon"],
                    "number": home_stop["number"], "stop_id": home_stop["id"], "at_depot": True,
                })
                continue
            last_event = max(day_events, key=lambda event: event["end"])
            if last_event["kind"] == "dwell":
                parked = last_event
            else:
                latitude, longitude = last_event["path"][-1]
                day_stops = [
                    stop for stop in route_stops if int(stop["day"]) == day_index
                ]
                parked = min(
                    day_stops,
                    # A depot may appear more than once in a route.  On an
                    # exact coordinate tie, retain its latest visit number so
                    # the animated stop labels never move backward.
                    key=lambda stop: (
                        (float(stop["lat"]) - latitude) ** 2
                        + (float(stop["lon"]) - longitude) ** 2,
                        -int(stop["number"]),
                    ),
                )
            if last_event["end"] < 1440:
                animation.append({
                    "day": day_index, "start": last_event["end"], "end": 1440,
                    "kind": "dwell", "lat": parked["lat"], "lon": parked["lon"],
                    "number": parked["number"], "stop_id": parked["id"], "at_depot": True,
                })
    mua_data: object = {"type": "FeatureCollection", "features": []}
    if mua_geojson and Path(mua_geojson).is_file():
        mua_data = json.loads(Path(mua_geojson).read_text(encoding="utf-8"))
    boundary: object | None = None
    if county_boundary_json and Path(county_boundary_json).is_file():
        records = json.loads(Path(county_boundary_json).read_text(encoding="utf-8"))
        if isinstance(records, list) and records and isinstance(records[0], dict):
            boundary = records[0].get("geojson")
    center = (sum(point["lat"] for point in all_points) / len(all_points), sum(point["lon"] for point in all_points) / len(all_points))
    payload = json.dumps({"routes": list(routes.values()), "dates": day_dates, "health": healthcare, "mua": mua_data, "boundary": boundary}, separators=(",", ":")).replace("</", "<\\/")
    output = Path(output_path) if output_path else schedule_path.with_name("vaccination_route_map.html")
    output.parent.mkdir(parents=True, exist_ok=True)
    """
    output.write_text(f'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Vaccination van routes</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{{margin:0;font-family:system-ui}}#map{{height:100vh}}.van-pin{{background:transparent;border:0}}.legend{{background:#fff;padding:8px;line-height:1.35}.schedule-popup{{max-height:280px;overflow:auto;min-width:260px}}.schedule-popup ol{{padding-left:22px;margin:4px 0}}</style></head><body><div id="map" aria-label="Vaccination van routes map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data={payload},map=L.map('map').setView([{center[0]:.6f},{center[1]:.6f}],10);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);const esc=x=>String(x).replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));const color=i=>`hsl(${{(i*137.508)%360}},72%,42%)`;const muaLayer=L.geoJSON(null,{{style:{{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}}}).addTo(map);if(data.boundary){{const county={{type:'Feature',properties:{{}},geometry:data.boundary}};data.mua.features.forEach(feature=>{{try{{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}}catch(error){{console.warn('Unable to clip MUA feature',error)}}}});L.geoJSON(data.boundary,{{style:{{color:'#000',weight:3,fillOpacity:0}}}}).addTo(map)}}else muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{{radius:3,color:'#18794e',fillOpacity:.75}}).addTo(map).bindPopup('Healthcare/depot: '+esc(x.name||x.source_id)));function pin(number,tint){{const svg=`<svg width="32" height="44" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${{tint}}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6.2" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700" fill="#111">${{number}}</text></svg>`;return L.divIcon({{className:'van-pin',html:svg,iconSize:[32,44],iconAnchor:[16,44],popupAnchor:[0,-38]}})}}function popup(route){{let body=`<div class="schedule-popup"><b>${{esc(route.van_id)}}</b>`;route.trips.forEach(trip=>{{body+=`<hr><b>${{esc(trip.date)}} · Trip ${{trip.trip_number}}</b><br>Depot: ${{esc(trip.depot_id)}}<br>${{trip.travel_minutes}} travel min · ${{trip.service_minutes}} service min<ol>`;trip.stops.forEach(stop=>{{body+=`<li>${{esc(stop.id)}} — ${{stop.doses}} doses</li>`}});body+='</ol>'}});return body+'</div>'}}data.routes.forEach((route,index)=>{{const tint=color(index),line=L.polyline(route.segments,{{color:tint,weight:5,opacity:.82}}).addTo(map).bindPopup(popup(route));line.on('click',()=>line.openPopup());route.stops.forEach(stop=>L.marker([stop.lat,stop.lon],{{icon:pin(stop.number,tint)}}).addTo(map).bindPopup(`<b>${{esc(route.van_id)}} · Stop ${{stop.number}}</b><br>${{esc(stop.id)}}<br>${{stop.doses}} doses`))}});const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const box=L.DomUtil.create('div','legend');box.innerHTML='<b>Vaccination routes</b><br>Colored line/pin: van route and ordered stop<br>Green: Existing healthcare/depot<br>Purple: MUA/P<br>Black: county boundary<br>Click a route for its full schedule';return box}};legend.addTo(map);</script></body></html>''',encoding="utf-8")
    """
    document = '''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Vaccination van routes</title><link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><style>body{margin:0;font-family:system-ui}#map{height:100vh}.van-pin{background:transparent;border:0}.legend{background:#fff;padding:8px;line-height:1.35}.schedule-popup{max-height:280px;overflow:auto;min-width:260px}.schedule-popup ol{padding-left:22px;margin:4px 0}</style></head><body><div id="map" aria-label="Vaccination van routes map"></div><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10);L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const color=i=>`hsl(${(i*137.508)%360},72%,42%)`;const muaLayer=L.geoJSON(null,{style:{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}).addTo(map);if(data.boundary){const county={type:'Feature',properties:{},geometry:data.boundary};data.mua.features.forEach(feature=>{try{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}catch(error){console.warn('Unable to clip MUA feature',error)}});L.geoJSON(data.boundary,{style:{color:'#000',weight:3,fillOpacity:0}}).addTo(map)}else muaLayer.addData(data.mua);data.health.forEach(x=>L.circleMarker([+x.latitude,+x.longitude],{radius:3,color:'#18794e',fillOpacity:.75}).addTo(map).bindPopup('Healthcare/depot: '+esc(x.name||x.source_id)));function pin(number,tint){const svg=`<svg width="32" height="44" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${tint}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6.2" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700" fill="#111">${number}</text></svg>`;return L.divIcon({className:'van-pin',html:svg,iconSize:[32,44],iconAnchor:[16,44],popupAnchor:[0,-38]})}function popup(route){let body=`<div class="schedule-popup"><b>${esc(route.van_id)}</b>`;route.trips.forEach(trip=>{body+=`<hr><b>${esc(trip.date)} · Trip ${trip.trip_number}</b><br>Depot: ${esc(trip.depot_id)}<br>${trip.travel_minutes} travel min · ${trip.service_minutes} service min<ol>`;trip.stops.forEach(stop=>{body+=`<li>${esc(stop.id)} — ${stop.doses} doses</li>`});body+='</ol>'});return body+'</div>'}data.routes.forEach((route,index)=>{const tint=color(index),line=L.polyline(route.segments,{color:tint,weight:5,opacity:.82}).addTo(map).bindPopup(popup(route));line.on('click',()=>line.openPopup());route.stops.forEach(stop=>L.marker([stop.lat,stop.lon],{icon:pin(stop.number,tint)}).addTo(map).bindPopup(`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>${esc(stop.id)}<br>${stop.doses} doses`))});const legend=L.control({position:'bottomleft'});legend.onAdd=()=>{const box=L.DomUtil.create('div','legend');box.innerHTML='<b>Vaccination routes</b><br>Colored line/pin: van route and ordered stop<br>Green: Existing healthcare/depot<br>Purple: MUA/P<br>Black: county boundary<br>Click a route for its full schedule';return box};legend.addTo(map);</script></body></html>'''
    document = document.replace(
        "data.routes.forEach(",
        "const routeLines=[],routeStops=[];const pinOffsets=new Map();function staggerStop(stop){const key=`${stop.lat.toFixed(7)},${stop.lon.toFixed(7)}`;const occurrence=pinOffsets.get(key)||0;pinOffsets.set(key,occurrence+1);if(!occurrence)return [stop.lat,stop.lon];const angle=occurrence*2.399963229728653;const radius=.00012*Math.ceil(occurrence/6);return [stop.lat+Math.sin(angle)*radius,stop.lon+Math.cos(angle)*radius/Math.max(.2,Math.cos(stop.lat*Math.PI/180))]}data.routes.forEach(",
    )
    document = document.replace("L.marker([stop.lat,stop.lon],", "L.marker(staggerStop(stop),")
    document = document.replace(
        "data.routes.forEach((route,index)=>{const tint=color(index),line=",
        "data.routes.forEach((route,index)=>{const tint=color(index),stops=L.layerGroup().addTo(map),line=",
    )
    document = document.replace(".addTo(map).bindPopup(`<b>${esc(route.van_id)} · Stop", ".addTo(stops).bindPopup(`<b>${esc(route.van_id)} · Stop")
    document = document.replace(
        "function popup(route){",
        "function mapsUrl(trip){const depot=`${trip.depot_lat},${trip.depot_lon}`,waypoints=trip.stops.map(stop=>`${stop.lat},${stop.lon}`).join('|'),params=new URLSearchParams({api:'1',origin:depot,destination:depot,travelmode:'driving'});if(waypoints)params.set('waypoints',waypoints);return `https://www.google.com/maps/dir/?${params}`}function popup(route){",
    )
    document = document.replace(
        "function popup(route){let body=`<div class=\"schedule-popup\"><b>${esc(route.van_id)}</b>`;",
        "function popup(route){let body=`<div class=\"schedule-popup\"><b>${esc(route.van_id)}</b>`;body+=`<details><summary>Google Maps directions (${route.trips.length} trips)</summary><ol>`+route.trips.map(trip=>`<li><a href=\"${esc(mapsUrl(trip))}\" target=\"_blank\" rel=\"noopener\">${esc(trip.date)} · Trip ${trip.trip_number}</a></li>`).join('')+'</ol></details>';",
    )
    document = document.replace(
        "{icon:pin(stop.number,tint)}).addTo(stops).bindPopup(`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>${esc(stop.id)}<br>${stop.doses} doses`)",
        "{icon:pin(stop.number,tint)}).addTo(stops).bindPopup(stop.kind==='depot_return'?`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>Return to depot: ${esc(stop.id)}`:stop.kind==='depot_start'?`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>Start at depot: ${esc(stop.id)}`:`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>${esc(stop.id)}<br>${stop.doses} doses`)",
    )
    document = document.replace(
        "Colored line/pin: van route and ordered stop<br>Green: Existing healthcare/depot",
        "Colored line/pin: van route and ordered stop, including depot starts and returns<br>Green: Existing healthcare/depot",
    )
    document = document.replace(
        "line.on('click',()=>line.openPopup());",
        "routeLines.push(line);routeStops.push(stops);line.on('click',()=>line.openPopup());line.on('mouseover',()=>{routeLines.forEach(other=>other.setStyle({opacity:other===line ? .82 : 0}));routeStops.forEach(other=>{if(other!==stops&&map.hasLayer(other))map.removeLayer(other)})});line.on('mouseout',()=>{routeLines.forEach(other=>other.setStyle({opacity:.82}));routeStops.forEach(other=>{if(!map.hasLayer(other))other.addTo(map)})});",
    )
    document = r'''<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vaccination van routes</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
:root{color-scheme:dark;font:14px/1.35 system-ui,sans-serif;background:#07111d;color:#e9f2ff}*{box-sizing:border-box}body{margin:0}#map{height:100vh}.leaflet-popup-content button{margin-top:8px}
.mode-toggle{display:none!important}.mode-toggle::before{content:"";position:absolute;z-index:0;top:6px;bottom:6px;left:6px;width:calc(50% - 6px);border-radius:999px;background:#a855f7;box-shadow:0 1px 5px #0002;transition:transform .24s ease}.mode-toggle.animation::before{transform:translateX(100%)}.mode-toggle button{position:relative;z-index:1;flex:1;border:0;border-radius:999px;padding:10px 15px;background:transparent;color:#e9f2ff;font:600 15px system-ui;cursor:pointer}.mode-toggle button.active{background:transparent;color:#e9f2ff}.legend-row{display:flex;align-items:center;gap:6px;line-height:20px;font-size:12px;color:#cbd9e7}.legend-icon{display:inline-flex;width:18px;height:18px;align-items:center;justify-content:center;flex:0 0 18px}.legend-dot{width:9px;height:9px;border-radius:50%;background:#18794e}.legend-square{width:12px;height:12px;background:rgba(182,95,207,.16);border:1px solid rgb(122,62,157)}.legend-pin{width:14px;height:16px}.legend-line{width:17px;border-top:3px solid #000}
#animation-controls{position:fixed;z-index:1000;left:16px;top:16px;width:340px;padding:12px;border:1px solid #ffffff20;border-radius:10px;background:#0a1725e8;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px);display:none}.timeline-top{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:13px;font-weight:650}.timeline-buttons{display:flex;align-items:center;gap:5px;margin-top:9px}.timeline-buttons button,.timeline-buttons select,#clear-isolation{border:1px solid #ffffff20;border-radius:6px;background:#a855f7;color:#e9f2ff;padding:6px 9px;font:inherit;cursor:pointer}.timeline-buttons button{font-size:16px;line-height:1}#timeline{width:100%;accent-color:#a855f7;margin:10px 0 3px}.time-row{display:flex;justify-content:space-between;color:#a9bed2;font-size:12px}.skip-night{display:block;margin-top:9px;color:#cbd9e7;font-size:12px;font-weight:600}.skip-night input{accent-color:#a855f7}.van-marker{background:transparent;border:0}.depot-badge{position:absolute;left:50%;top:29px;transform:translateX(-50%);white-space:nowrap;border-radius:999px;background:#18334b;color:#e9f2ff;padding:2px 5px;font:600 9px system-ui;box-shadow:0 1px 3px #0005}.stop-marker{background:transparent;border:0}.isolation{margin-top:8px;font-size:12px;color:#cbd9e7}.legend{background:#0a1725e8;color:#e9f2ff;padding:8px;border:1px solid #ffffff20;border-radius:10px;box-shadow:0 8px 30px #0008;backdrop-filter:blur(8px);line-height:1.35}
</style></head><body>
<div id="map" aria-label="Vaccination van routes map"></div>
<div class="mode-toggle" role="group" aria-label="Route display"><button id="map-mode" class="active">Map</button><button id="animation-mode">Animation</button></div>
<section id="animation-controls" aria-label="Animation controls"><div class="timeline-top"><span id="date-label"></span><strong id="clock-label"></strong></div><input id="timeline" type="range" min="0" value="480" aria-label="Scrubbable campaign timeline"><div class="time-row"><span id="timeline-start"></span><span id="timeline-end"></span></div><div class="timeline-buttons"><button id="previous-day" title="Previous day">◀ Day</button><button id="play" title="Play animation">▶</button><button id="next-day" title="Next day">Day ▶</button><select id="speed" aria-label="Animation speed"><option value="0.25">¼×</option><option value="1" selected>1×</option><option value="4">4×</option><option value="16">16×</option></select></div><label class="skip-night"><input id="skip-night" type="checkbox"> Skip night (1 hr)</label><div id="isolation" class="isolation" hidden>Showing one van <button id="clear-isolation">Show all</button></div></section>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script><script src="https://unpkg.com/@turf/turf@6.5.0/turf.min.js"></script><script>
const data=__PAYLOAD__,map=L.map('map').setView([__LAT__,__LON__],10),colors=['#175cd3','#c4320a','#7a3e9d','#087443','#b42318','#026aa2'];
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}).addTo(map);
const esc=value=>String(value).replace(/[&<>"']/g,character=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[character]));
const muaLayer=L.geoJSON(null,{style:{color:'#7a3e9d',weight:2,fillColor:'#b65fcf',fillOpacity:.16}}).addTo(map);if(data.boundary){const county={type:'Feature',properties:{},geometry:data.boundary};data.mua.features.forEach(feature=>{try{const clipped=turf.intersect(feature,county);if(clipped)muaLayer.addData(clipped)}catch(error){console.warn('Unable to clip MUA feature',error)}});L.geoJSON(data.boundary,{style:{color:'#000',weight:3,fillOpacity:0}}).addTo(map)}else muaLayer.addData(data.mua);data.health.forEach(location=>L.circleMarker([+location.latitude,+location.longitude],{radius:3,color:'#18794e',fillOpacity:.75}).addTo(map).bindPopup('Healthcare/depot: '+esc(location.name||location.source_id)));
const staticRoutes=L.layerGroup().addTo(map),animationVans=L.layerGroup(),animationStops=L.layerGroup();
const routeById=new Map(data.routes.map((route,index)=>[route.van_id,{route,color:colors[index%colors.length]}]));let animationMode=false,playing=false,campaignMinute=480,isolateId=null,lastFrame=null;
const modeToggle=document.querySelector('.mode-toggle'),modeMap=document.querySelector('#map-mode'),modeAnimation=document.querySelector('#animation-mode'),controls=document.querySelector('#animation-controls'),slider=document.querySelector('#timeline'),dateLabel=document.querySelector('#date-label'),clockLabel=document.querySelector('#clock-label'),isolation=document.querySelector('#isolation'),timelineStart=document.querySelector('#timeline-start'),timelineEnd=document.querySelector('#timeline-end'),skipNight=document.querySelector('#skip-night');if(new URLSearchParams(location.search).get('embed')==='workspace')modeToggle.hidden=true;timelineStart.textContent=data.dates[0]||'Start';timelineEnd.textContent=data.dates.at(-1)||'End';
function numberedPin(number,color){return L.divIcon({className:'stop-marker',iconSize:[30,42],iconAnchor:[15,42],html:`<svg width="30" height="42" viewBox="0 0 24 34" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="${color}" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="6" fill="#fff"/><text x="12" y="15" text-anchor="middle" font-family="system-ui" font-size="7" font-weight="700">${number}</text></svg>`})}
function vanIcon(color,atDepot=false){return L.divIcon({className:'van-marker',iconSize:[34,30],iconAnchor:[17,15],popupAnchor:[0,-13],html:`${atDepot?'<span class="depot-badge">At depot</span>':''}<svg width="34" height="30" viewBox="0 0 34 30" xmlns="http://www.w3.org/2000/svg"><rect x="3" y="7" width="23" height="14" rx="3" fill="${color}" stroke="#fff" stroke-width="2"/><path d="M26 11h4l3 4v6h-7z" fill="${color}" stroke="#fff" stroke-width="2"/><circle cx="10" cy="23" r="3" fill="#172b4d"/><circle cx="27" cy="23" r="3" fill="#172b4d"/></svg>`})}
function mapsUrl(trip){const depot=`${trip.depot_lat},${trip.depot_lon}`,waypoints=trip.stops.map(stop=>`${stop.lat},${stop.lon}`).join('|'),params=new URLSearchParams({api:'1',origin:depot,destination:depot,travelmode:'driving'});if(waypoints)params.set('waypoints',waypoints);return `https://www.google.com/maps/dir/?${params}`}
function staticPopup(route){let body=`<b>${esc(route.van_id)}</b><br>${route.trips.length} scheduled trip${route.trips.length===1?'':'s'}<details><summary>Google Maps directions</summary><ol>`;route.trips.forEach(trip=>{body+=`<li><a href="${esc(mapsUrl(trip))}" target="_blank" rel="noopener">${esc(trip.date)} · Trip ${trip.trip_number}</a><br>${trip.travel_minutes} travel min · ${trip.service_minutes} service min</li>`});return body+'</ol></details>'}
const mapRouteLayers=[];data.routes.forEach((route,index)=>{const color=colors[index%colors.length],routeLayer=L.layerGroup().addTo(staticRoutes),line=L.polyline(route.segments,{color,weight:5,opacity:.82}).addTo(routeLayer).bindPopup(staticPopup(route));route.stops.forEach(stop=>L.marker([stop.lat,stop.lon],{icon:numberedPin(stop.number,color)}).addTo(routeLayer).bindPopup(`<b>${esc(route.van_id)} · Stop ${stop.number}</b><br>${esc(stop.id)}`));mapRouteLayers.push(routeLayer);line.on('click',()=>line.openPopup());line.on('mouseover',()=>mapRouteLayers.forEach(other=>{if(other!==routeLayer)staticRoutes.removeLayer(other)}));line.on('mouseout',()=>mapRouteLayers.forEach(other=>{if(other!==routeLayer)staticRoutes.addLayer(other)}))});
function locate(path,fraction){if(path.length===1)return path[0];const lengths=[];let total=0;for(let index=1;index<path.length;index++){const dx=path[index][0]-path[index-1][0],dy=path[index][1]-path[index-1][1],length=Math.hypot(dx,dy);lengths.push(length);total+=length}let remaining=fraction*total;for(let index=1;index<path.length;index++){const length=lengths[index-1];if(remaining<=length||index===path.length-1){const share=length?remaining/length:0;return [path[index-1][0]+(path[index][0]-path[index-1][0])*share,path[index-1][1]+(path[index][1]-path[index-1][1])*share]}remaining-=length}return path[path.length-1]}
function separateCoincidentVans(position,occupied){const key=`${position[0].toFixed(6)},${position[1].toFixed(6)}`,index=occupied.get(key)||0;occupied.set(key,index+1);if(!index)return position;const angle=index*2.399963229728653,radius=.00018*Math.ceil(index/6);return [position[0]+Math.sin(angle)*radius,position[1]+Math.cos(angle)*radius/Math.max(.2,Math.cos(position[0]*Math.PI/180))]}
function formatClock(value){const hour=Math.floor(value/60)%24,minutes=Math.floor(value%60);return `${hour%12||12}:${String(minutes).padStart(2,'0')} ${hour<12?'AM':'PM'}`}
function overnightWindows(){const work=Array.from({length:data.dates.length},()=>null);data.routes.forEach(route=>(route.animation||[]).forEach(event=>{if(event.kind!=='travel'&&event.kind!=='reposition')return;const window=work[event.day]||(work[event.day]={start:Infinity,end:-Infinity});window.start=Math.min(window.start,event.start);window.end=Math.max(window.end,event.end)}));const windows=[];for(let day=0;day<work.length-1;day++){if(!work[day]||!work[day+1])continue;const start=day*1440+work[day].end,end=(day+1)*1440+work[day+1].start;if(end>start)windows.push({start,end})}return windows}
function sliderMinute(actual){let removed=0;for(const window of skipNight.checked?overnightWindows():[]){const visibleStart=window.start-removed,duration=window.end-window.start;if(actual<=window.start)break;if(actual<window.end)return visibleStart+(actual-window.start)*60/duration;removed+=duration-60}return actual-removed}
function campaignTime(value){let removed=0;for(const window of skipNight.checked?overnightWindows():[]){const visibleStart=window.start-removed,visibleEnd=visibleStart+60,duration=window.end-window.start;if(value<=visibleStart)break;if(value<visibleEnd)return window.start+(value-visibleStart)*duration/60;removed+=duration-60}return value+removed}
function playbackMultiplier(){for(const window of skipNight.checked?overnightWindows():[]){if(campaignMinute>window.start&&campaignMinute<window.end)return (window.end-window.start)/60}return 1}
function updateTimelineScale(){slider.max=Math.max(0,sliderMinute(data.dates.length*1440-1));slider.value=sliderMinute(campaignMinute)}
function currentTime(){return {day:Math.floor(campaignMinute/1440),minute:campaignMinute%1440}}
function activeEvent(route){const time=currentTime(),events=(route.animation||[]).filter(event=>event.day===time.day);return events.find(event=>time.minute>=event.start&&time.minute<=event.end)||events.find(event=>event.at_depot)}
function isolateVan(vanId){isolateId=vanId;isolation.hidden=!vanId;renderAnimation()}
function renderAnimation(){const time=currentTime(),occupied=new Map();updateTimelineScale();dateLabel.textContent=data.dates[time.day]||`Day ${time.day+1}`;clockLabel.textContent=formatClock(time.minute);animationVans.clearLayers();animationStops.clearLayers();for(const [vanId,entry] of routeById){if(isolateId&&vanId!==isolateId)continue;let event=activeEvent(entry.route);if(!event){const depots=entry.route.stops.filter(stop=>stop.kind&&stop.day<=time.day),depot=depots.at(-1)||entry.route.stops[0];event={kind:'dwell',lat:depot.lat,lon:depot.lon,number:depot.number,at_depot:true}}let position;if(event.kind==='travel'||event.kind==='reposition'){position=locate(event.path,(time.minute-event.start)/Math.max(event.end-event.start,.001))}else position=[event.lat,event.lon];const displayPosition=separateCoincidentVans(position,occupied);if(event.kind==='dwell')L.marker(displayPosition,{icon:numberedPin(event.number,entry.color),interactive:false}).addTo(animationStops);const marker=L.marker(displayPosition,{icon:vanIcon(entry.color,event.at_depot)}).addTo(animationVans);marker.bindPopup(`<b>${esc(vanId)}</b><br>${event.at_depot?'At depot · refilling':event.kind==='dwell'?`Parked at stop ${event.number}`:event.kind==='reposition'?'Relocating to depot':'Travelling'}<br><button data-isolate="${esc(vanId)}">Isolate van</button>`);marker.on('popupopen',popup=>{const button=popup.popup.getElement().querySelector('[data-isolate]');if(button)button.onclick=()=>{isolateVan(vanId);map.closePopup()}})}if(!map.hasLayer(animationVans))animationVans.addTo(map);if(!map.hasLayer(animationStops))animationStops.addTo(map)}
function setMode(animate){animationMode=animate;modeToggle.classList.toggle('animation',animate);modeMap.classList.toggle('active',!animate);modeAnimation.classList.toggle('active',animate);controls.style.display=animate?'block':'none';if(animate){map.removeLayer(staticRoutes);renderAnimation()}else{playing=false;document.querySelector('#play').textContent='▶';map.removeLayer(animationVans);map.removeLayer(animationStops);staticRoutes.addTo(map)}}
function moveDay(delta){campaignMinute=Math.max(0,Math.min(data.dates.length*1440-1,campaignMinute+delta*1440));renderAnimation()}
modeMap.onclick=()=>setMode(false);modeAnimation.onclick=()=>setMode(true);slider.oninput=()=>{campaignMinute=campaignTime(Number(slider.value));renderAnimation()};skipNight.onchange=renderAnimation;document.querySelector('#previous-day').onclick=()=>moveDay(-1);document.querySelector('#next-day').onclick=()=>moveDay(1);document.querySelector('#clear-isolation').onclick=()=>isolateVan(null);
document.querySelector('#play').onclick=()=>{playing=!playing;document.querySelector('#play').textContent=playing?'❚❚':'▶';lastFrame=null;if(playing)requestAnimationFrame(tick)};
function tick(timestamp){if(!playing)return;if(lastFrame!==null){const speed=Number(document.querySelector('#speed').value),elapsed=(timestamp-lastFrame)/1000;campaignMinute+=elapsed*60*speed*playbackMultiplier();if(campaignMinute>data.dates.length*1440-1){campaignMinute=data.dates.length*1440-1;playing=false;document.querySelector('#play').textContent='▶'}renderAnimation()}lastFrame=timestamp;if(playing)requestAnimationFrame(tick)}
setMode(new URLSearchParams(location.search).get('mode')==='animation');
const legend=L.control({position:'bottomleft'});legend.onAdd=()=>{const box=L.DomUtil.create('div','legend');box.innerHTML='<b>Vaccination routes</b><div class="legend-row"><span class="legend-icon"><span class="legend-dot"></span></span>Existing healthcare/depot</div><div class="legend-row"><span class="legend-icon"><svg class="legend-pin" viewBox="0 0 24 34" aria-hidden="true"><path d="M12 0C5.37 0 0 5.37 0 12c0 9.2 12 22 12 22s12-12.8 12-22C24 5.37 18.63 0 12 0z" fill="#175cd3" stroke="#fff" stroke-width="1.4"/><circle cx="12" cy="12" r="4.2" fill="#fff"/></svg></span>Mobile van</div><div class="legend-row"><span class="legend-icon"><span class="legend-square"></span></span>HRSA MUA/P</div><div class="legend-row"><span class="legend-icon"><span class="legend-line"></span></span>County boundary</div><small>Map: routes and stops<br>Animation: vans follow paths</small>';return box};legend.addTo(map);
</script></body></html>'''
    output.write_text(document.replace("__PAYLOAD__", payload).replace("__LAT__", f"{center[0]:.6f}").replace("__LON__", f"{center[1]:.6f}"), encoding="utf-8")
    if not report_progress("Routes", len(ordered_trips), len(ordered_trips)):
        print(f"    Routes: [{'#' * 24}] {len(ordered_trips)}/{len(ordered_trips)}", flush=True)
    return output


def relabel_existing_route_map(
    route_map_html: str | Path,
    schedule_json: str | Path,
    *,
    location_ids: Mapping[str, int],
) -> Path:
    """Update a previously rendered route map to use stable location IDs.

    Older maps already contain the solver's road geometry.  Reusing that
    payload avoids rerunning routing merely to replace sequential pin labels.
    """
    map_path, schedule_path = Path(route_map_html), Path(schedule_json)
    page = map_path.read_text(encoding="utf-8")
    schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
    resolved_ids = dict(location_ids)
    scheduled_sources = {
        str(stop.get("stop_id", "")).removeprefix("stop:").split("#", 1)[0]
        for trip in schedule.get("trips", []) if isinstance(trip, dict)
        for stop in trip.get("stops", []) if isinstance(stop, dict)
    }
    # Historical schedules may include a stop that is absent from the current
    # candidate CSV.  Give it a compact ID too; never retain its old visit
    # sequence number as though that were a place identity.
    next_id = max(resolved_ids.values(), default=0) + 1
    for source_id in sorted(scheduled_sources - set(resolved_ids)):
        resolved_ids[source_id] = next_id
        next_id += 1
    source_by_coordinate: dict[tuple[float, float], int] = {}
    for trip in schedule.get("trips", []):
        if not isinstance(trip, dict):
            continue
        for stop in trip.get("stops", []):
            if not isinstance(stop, dict):
                continue
            source_id = str(stop.get("stop_id", "")).removeprefix("stop:").split("#", 1)[0]
            location_id = resolved_ids.get(source_id)
            if location_id is not None:
                source_by_coordinate[(round(float(stop["latitude"]), 7), round(float(stop["longitude"]), 7))] = location_id
    match = re.search(r"const data=(\{.*\}),map=L\.map", page, flags=re.DOTALL)
    if match is None:
        raise ValueError(f"Route map does not contain an embedded route payload: {map_path}")
    data = json.loads(match.group(1))
    for route in data.get("routes", []):
        for stop in route.get("stops", []):
            if stop.get("kind") in {"depot_start", "depot_return"}:
                stop["number"] = 0
                continue
            key = (round(float(stop["lat"]), 7), round(float(stop["lon"]), 7))
            if (location_id := source_by_coordinate.get(key)) is not None:
                stop["number"] = location_id
                stop["id"] = f"Location {location_id}"
        for event in route.get("animation", []):
            if event.get("at_depot"):
                event["number"] = 0
                continue
            if event.get("kind") == "dwell":
                key = (round(float(event["lat"]), 7), round(float(event["lon"]), 7))
                if (location_id := source_by_coordinate.get(key)) is not None:
                    event["number"] = location_id
                    event["stop_id"] = f"Location {location_id}"
    replacement = "const data=" + json.dumps(data, separators=(",", ":")).replace("</", "<\\/") + ",map=L.map"
    map_path.write_text(page[:match.start()] + replacement + page[match.end():], encoding="utf-8")
    return map_path


def generate_nhts_mobility_validation(
    finished_chains_csv: str | Path,
    *,
    nhts_persons_csv: str | Path,
    nhts_trips_csv: str | Path,
    cbsa: str,
    output_path: str | Path | None = None,
    trip_legs_csv: str | Path | None = None,
    top_chains: int = 10,
) -> Path:
    """Write the four-panel weighted-NHTS validation PNG for a completed run.

    ``finished_chains_csv`` is the scheduler's ``weekly_trip_chains.csv``.
    Its sibling ``weekly_trip_legs.csv`` is used automatically unless supplied.
    A JSON copy of the calculated comparison is written alongside the PNG for
    audit and reuse.
    """
    chains = Path(finished_chains_csv)
    if not chains.is_file():
        raise FileNotFoundError(f"Completed chain CSV was not found: {chains}")
    legs = Path(trip_legs_csv) if trip_legs_csv else chains.with_name("weekly_trip_legs.csv")
    if not legs.is_file():
        raise FileNotFoundError(f"Trip-leg CSV was not found: {legs}")
    if top_chains < 1:
        raise ValueError("top_chains must be at least 1")

    image = Path(output_path) if output_path else chains.with_name("nhts_mobility_validation.png")
    image.parent.mkdir(parents=True, exist_ok=True)
    comparison = validate_weekly_assignment(
        chains,
        legs,
        nhts_persons_csv,
        nhts_trips_csv,
        cbsa=cbsa,
        output_path=image.with_suffix(".json"),
        top_chains=top_chains,
    )
    categories = comparison["categories"]
    bins = comparison["trip_count_bins"]
    target, simulation = comparison["weighted_nhts"], comparison["simulation"]

    figure, axes = plt.subplots(2, 2, figsize=(16, 12), constrained_layout=True)
    figure.suptitle("NHTS Weekly Mobility Validation", fontsize=20)
    blue, orange = "#1f77b4", "#ff7f0e"

    def paired_bars(axis, labels: list[str], first: list[float], second: list[float], title: str, *, rotate: bool = False) -> None:
        positions = list(range(len(labels)))
        axis.bar([value - 0.18 for value in positions], first, width=0.36, color=blue, label="Weighted NHTS")
        axis.bar([value + 0.18 for value in positions], second, width=0.36, color=orange, label="Weekly simulation")
        axis.set_xticks(positions, labels, rotation=35 if rotate else 0, ha="right" if rotate else "center")
        axis.set_ylabel("Probability")
        axis.set_title(title)

    paired_bars(
        axes[0, 0], categories,
        [target["destination"][category] for category in categories],
        [simulation["destination"][category] for category in categories],
        "Activity destination shares", rotate=True,
    )
    axes[0, 0].legend()
    paired_bars(
        axes[0, 1], bins,
        [target["trip_counts"][trip_bin] for trip_bin in bins],
        [simulation["trip_counts"][trip_bin] for trip_bin in bins],
        "Daily trip-count distribution",
    )
    axes[0, 1].set_xlabel("Trips per person-day")

    chain_labels = comparison["top_chains"]
    positions = list(range(len(chain_labels)))
    axes[1, 0].barh([value - 0.18 for value in positions], [target["chains"].get(chain, 0) for chain in chain_labels], height=0.36, color=blue, label="Weighted NHTS")
    axes[1, 0].barh([value + 0.18 for value in positions], [simulation["chains"].get(chain, 0) for chain in chain_labels], height=0.36, color=orange, label="Weekly simulation")
    axes[1, 0].set_yticks(positions, chain_labels)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_xlabel("Probability")
    axes[1, 0].set_title("Most common complete chains")

    residual = [[comparison["od_residual"][f"{origin}|{destination}"] for destination in categories] for origin in categories]
    maximum = max(abs(value) for row in residual for value in row) or 1.0
    image_plot = axes[1, 1].imshow(residual, cmap="RdBu_r", vmin=-maximum, vmax=maximum)
    axes[1, 1].set_xticks(range(len(categories)), categories, rotation=35, ha="right")
    axes[1, 1].set_yticks(range(len(categories)), categories)
    axes[1, 1].set_title("OD residual: simulation − NHTS")
    colorbar = figure.colorbar(image_plot, ax=axes[1, 1])
    colorbar.set_label("Probability-point difference")

    figure.savefig(image, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return image
