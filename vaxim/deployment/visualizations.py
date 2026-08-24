"""Publication-quality diagnostics for completed Vaxim mobility assignments."""
from __future__ import annotations

import csv
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vaxim.mobility.weekly_validation import validate_weekly_assignment


def generate_optimizer_map(
    frontier_csv: str | Path,
    healthcare_csv: str | Path,
    *,
    row_number: int = 1,
    output_path: str | Path | None = None,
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
    output.write_text(f"""<!doctype html>
<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>Mobile vaccination vans - {title}</title>
<link rel=\"stylesheet\" href=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.css\"><style>body{{margin:0;font-family:system-ui,sans-serif}}#map{{height:100vh}}.legend{{background:#fff;padding:8px;border-radius:4px}}</style></head>
<body><div id=\"map\"></div><script src=\"https://unpkg.com/leaflet@1.9.4/dist/leaflet.js\"></script><script>
const map=L.map('map').setView([{center_lat:.7f},{center_lon:.7f}],11);L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{maxZoom:19,attribution:'&copy; OpenStreetMap contributors'}}).addTo(map);
{''.join(markers)}
const legend=L.control({{position:'bottomleft'}});legend.onAdd=()=>{{const d=L.DomUtil.create('div','legend');d.innerHTML='<b>{title}</b><br>Green: existing healthcare<br>Pin/red circle: mobile van and radius';return d;}};legend.addTo(map);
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


def generate_optimizer_visualizations(frontier_csv: str | Path, healthcare_csv: str | Path) -> dict[str, object]:
    """Generate the Pareto PNG and all distinct solution maps for a run."""

    chart = generate_pareto_frontier_plot(frontier_csv)
    maps = generate_all_optimizer_maps(frontier_csv, healthcare_csv)
    return {"pareto_chart": chart, "maps": maps}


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
