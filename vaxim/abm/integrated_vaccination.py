"""Mixed uptake ensemble with one detailed vaccination-and-SEIRD seed."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .runner import run_simulation
from .sampling import representative_agent_ids
from .vaccination import VaccinationOutlet, simulate_vaccination_uptake
from .visualization import generate_webgl_visualization


def _derive_poi_catalog(ticks_path: Path, destination: Path) -> Path:
    """Recover activity locations from a prepared tick trace for manual reruns."""
    required = {"restaurants", "recreation", "errands"}
    seen: set[tuple[str, str, str]] = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ticks_path.open(newline="", encoding="utf-8-sig") as source, destination.open("w", newline="", encoding="utf-8") as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=["poi_id", "category", "longitude", "latitude"])
        writer.writeheader()
        for row in reader:
            category = str(row.get("location_category") or "").strip()
            if category not in required | {"workplace", "schools"}:
                continue
            longitude, latitude = str(row.get("lon") or "").strip(), str(row.get("lat") or "").strip()
            key = (category, longitude, latitude)
            if longitude and latitude and key not in seen:
                seen.add(key)
                writer.writerow({"poi_id": f"derived:{category}:{len(seen)}", "category": category, "longitude": longitude, "latitude": latitude})
    found = {category for category, _, _ in seen}
    missing = required - found
    if missing:
        raise ValueError(f"Prepared tick trace lacks required activity categories: {', '.join(sorted(missing))}")
    return destination


def _prepared_trace_for_missing_catalog(candidate: Path) -> Path | None:
    """Find the prior ABM trace for the county named by a missing POI file."""
    suffix = "_pois.csv"
    if not candidate.name.endswith(suffix):
        return None
    county_key = candidate.name.removesuffix(suffix)
    trace = Path("output") / f"{county_key}_need_abm" / "need_agent_ticks.csv"
    return trace if trace.is_file() else None


def _resolve_poi_catalog(poi_csv: str | Path | None, output_dir: Path) -> Path:
    if poi_csv:
        candidate = Path(poi_csv)
        if candidate.is_file():
            return candidate
        trace = _prepared_trace_for_missing_catalog(candidate)
        if trace:
            return _derive_poi_catalog(trace, output_dir / "derived_mobility_pois.csv")
        raise FileNotFoundError(f"Matching mobility POI catalog was not found: {candidate}")
    traces = list(Path("output").glob("*_need_abm/need_agent_ticks.csv"))
    if len(traces) == 1:
        return _derive_poi_catalog(traces[0], output_dir / "derived_mobility_pois.csv")
    raise FileNotFoundError("No mobility POI catalog was supplied and no unique prepared output/*_need_abm/need_agent_ticks.csv trace was found")


def run_integrated_uptake(population_csv: str | Path, behavior_model_path: str | Path, outlets: list[VaccinationOutlet], output_dir: str | Path, poi_csv: str | Path | None, road_edges_csv: str | Path, *, mua_geojson: str | Path | None = None, county_boundary_json: str | Path | None = None, days: int = 30, seeds: list[int], integrated_days: int = 7, integrated_agents: int = 1_000) -> dict[str, Path]:
    """Run all but the last seed as uptake-only and reserve the last for SEIRD."""
    # Kept local so importing this module from deployment operations does not
    # re-enter the deployment package before its operations module is loaded.
    from vaxim.deployment.visualizations import generate_abm_uptake_map

    if len(seeds) < 2:
        raise ValueError("Integrated uptake requires at least two seeds")
    root = Path(output_dir); root.mkdir(parents=True, exist_ok=True)
    ordinary, integrated_seed = seeds[:-1], seeds[-1]
    uptake = simulate_vaccination_uptake(population_csv, behavior_model_path, outlets, root / "uptake_only", days=days, seeds=ordinary)
    uptake_map = generate_abm_uptake_map(
        uptake["events"],
        uptake["summary"],
        mua_geojson=mua_geojson,
        county_boundary_json=county_boundary_json,
        output_path=root / "vaccination_uptake_map.html",
    )
    poi_path = _resolve_poi_catalog(poi_csv, root)
    selected_ids = representative_agent_ids(population_csv, integrated_agents, integrated_seed)
    integrated = run_simulation(population_csv, poi_path, root / "integrated_seed", days=integrated_days, agent_ids=selected_ids, trace_agent_count=integrated_agents, seed=integrated_seed, vaccination_model_path=behavior_model_path, vaccination_outlets=outlets)
    viewer = generate_webgl_visualization(integrated["ticks"], road_edges_csv, root / "integrated_animation.html", population_path=population_csv, seird_path=integrated["seird"], tick_minutes=60, max_agents=integrated_agents, seed=integrated_seed, vaccination_outlets=outlets, mua_geojson=mua_geojson, county_boundary_json=county_boundary_json)
    data_js = viewer["data"].with_name("integrated_animation_data.js")
    data_js.write_text("window.__needWebglData=" + viewer["data"].read_text(encoding="utf-8").replace("</", "<\\/") + ";", encoding="utf-8")
    html = viewer["html"].read_text(encoding="utf-8")
    html = html.replace('<script src="deck.gl-8.9.36.min.js"></script>', '<script src="deck.gl-8.9.36.min.js"></script><script src="integrated_animation_data.js"></script>')
    html = html.replace("if (embeddedData) {", "if (window.__needWebglData) { data = window.__needWebglData; } else if (embeddedData) {")
    viewer["html"].write_text(html, encoding="utf-8")
    return {"uptake_events": uptake["events"], "uptake_summary": uptake["summary"], "uptake_map": uptake_map, **{f"integrated_{name}": path for name, path in integrated.items()}, "animation": viewer["html"], "animation_data": data_js}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run nine uptake-only seeds plus one integrated SEIRD seed.")
    parser.add_argument("request_json"); parser.add_argument("--pois"); parser.add_argument("--road-edges", required=True)
    parser.add_argument("--integrated-days", type=int, default=7); parser.add_argument("--integrated-agents", type=int, default=1_000)
    args = parser.parse_args(); request = json.loads(Path(args.request_json).read_text(encoding="utf-8"))
    outlets = [VaccinationOutlet(**item) for item in request["outlets"]]
    paths = run_integrated_uptake(request["population_csv"], request["behavior_model_path"], outlets, request["output_dir"], args.pois, args.road_edges, days=int(request.get("days") or 30), seeds=list(request["seeds"]), integrated_days=args.integrated_days, integrated_agents=args.integrated_agents)
    for name, path in paths.items(): print(f"{name}: {path}")


if __name__ == "__main__": main()
