"""Matched, reproducible plan/no-plan disease experiments using the real ABM."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import statistics
from datetime import date
from pathlib import Path

from .runner import run_simulation, load_config, _apply_cbsa_calibration
from .sampling import representative_agent_ids
from .vaccination import VaccinationOutlet


def scheduled_outlets(outlets: list[VaccinationOutlet], route_path: Path, days: int) -> list[VaccinationOutlet]:
    """Use each scheduled stop's daily delivered doses, not all-day clinic defaults."""
    route = json.loads(route_path.read_text(encoding="utf-8"))
    start = date.fromisoformat(route["start_date"])
    capacities = {outlet.outlet_id: [0] * days for outlet in outlets}
    for trip in route["trips"]:
        day = (date.fromisoformat(trip["date"]) - start).days
        if not 0 <= day < days:
            continue
        for stop in trip["stops"]:
            site = stop["stop_id"].removeprefix("stop:").split("#visit-")[0]
            if site in capacities:
                capacities[site][day] += int(stop.get("doses_delivered", 0))
    return [VaccinationOutlet(**{**outlet.__dict__, "daily_capacities": tuple(capacities[outlet.outlet_id])})
            for outlet in outlets]


def summarize_series(path: Path, tick_minutes: int) -> dict[str, float]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(stream)]
    if not rows:
        raise ValueError("The disease simulation produced no aggregate counts")
    end = rows[-1]
    peak = max(rows, key=lambda row: row["infectious"])
    return {**{f"final_{key}": end[key] for key in ("susceptible", "exposed", "infectious", "recovered", "dead")},
            "new_infection_events": end["cumulative_infection_events"] - end["initial_infectious"],
            "ever_infected": end["ever_infected"],
            "peak_infectious": peak["infectious"], "peak_day": peak["minute"] / 1440,
            "infectious_person_days": sum(row["infectious"] for row in rows) * tick_minutes / 1440}


def _stats(values):
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values) if len(values) > 1 else 0.0}


def _digest(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample_outlets(outlets: list[VaccinationOutlet], days: int, fraction: float) -> list[VaccinationOutlet]:
    """Scale campaign resources to the sampled population, retaining dose totals."""
    scaled = []
    for outlet in outlets:
        cumulative, allocated, profile = 0.0, 0, []
        for day in range(days):
            cumulative += outlet.capacity_on(day) * fraction
            target = round(cumulative)
            profile.append(target - allocated)
            allocated = target
        scaled.append(VaccinationOutlet(**{**outlet.__dict__, "daily_capacities": tuple(profile)}))
    return scaled


def compare_infection(population_csv: str, model_path: str, poi_csv: str, outlets: list[VaccinationOutlet],
                      output_dir: str | Path, *, days: int, seeds: list[int] | None = None,
                      sample_size: int = 1000, progress=lambda _text: None) -> dict[str, Path]:
    """Run two scenario arms over identical sampled agents and paired random seeds.

    Baseline vaccination flags remain in both arms; only additional campaign
    vaccinations and their visits differ. This is a synthetic sensitivity study.
    """
    seeds = [0, 1, 2, 3, 4] if seeds is None else seeds
    if not seeds or len(set(seeds)) != len(seeds) or days < 1 or sample_size < 1:
        raise ValueError("Comparison requires positive duration/sample size and distinct seeds")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    ids = representative_agent_ids(population_csv, sample_size, 42)
    if not ids:
        raise ValueError("No simulation agents are available")
    with Path(population_csv).open(encoding="utf-8-sig", newline="") as stream:
        population_size = sum(1 for _ in csv.DictReader(stream))
    capacity_fraction = len(ids) / population_size
    simulated_outlets = sample_outlets(outlets, days, capacity_fraction)
    config = load_config()
    _apply_cbsa_calibration(config, population_csv, poi_csv, refresh=False)
    config["simulation_days"] = days
    config_path = root / "resolved_config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    rows = []
    for seed in seeds:
        for arm in ("without_plan", "with_plan"):
            progress(f"Comparing infection: {arm.replace('_', ' ')}, seed {seed + 1} of {len(seeds)}")
            paths = run_simulation(population_csv, poi_csv, root / f"seed_{seed}" / arm,
                                   config_path=config_path, days=days, agent_ids=ids,
                                   trace_agent_count=1, seed=seed, calibrate_nhts=False,
                                   vaccination_model_path=model_path if arm == "with_plan" else None,
                                   vaccination_outlets=simulated_outlets if arm == "with_plan" else None)
            rows.append({"seed": seed, "arm": arm, **summarize_series(paths["seird"], int(config["tick_minutes"]))})
    metrics = {}
    for metric in rows[0].keys() - {"seed", "arm"}:
        without = [row[metric] for row in rows if row["arm"] == "without_plan"]
        with_plan = [row[metric] for row in rows if row["arm"] == "with_plan"]
        delta = [right - left for left, right in zip(without, with_plan)]
        metrics[metric] = {"without_plan": _stats(without), "with_plan": _stats(with_plan),
                           "paired_difference_with_minus_without": _stats(delta),
                           "relative_mean_change_percent": 100 * statistics.mean(delta) / statistics.mean(without) if statistics.mean(without) else None}
    summary = {"days": days, "seeds": seeds, "paired_runs": len(seeds), "agents_per_arm": len(ids),
               "source_population_size": population_size, "capacity_sample_fraction": capacity_fraction,
               "metrics": metrics, "assumptions": {
                   "baseline": "Existing population vaccination flags are retained in both arms. Without-plan removes only the additional campaign and campaign visits.",
                   "disease": "Configured synthetic SEIRD parameters, not disease-specific calibrated predictions.",
                   "pairing": "Identical agents, initial conditions, configuration and seed within each pair; random trajectories can diverge after intervention.",
                   "vaccination": "Protection applies on arrival; no vaccine-specific protection delay is modeled. Scheduled daily doses constrain campaign outlets.",
                   "scale": "Counts describe the simulated sample only, without county-population extrapolation.",
                   "capacity": "Scheduled daily doses are scaled by sample size divided by source population size, with cumulative rounding per site; a sample does not receive the whole population's fleet capacity.",
                   "uncertainty": "Means and sample standard deviations across matched stochastic runs; not observational causal estimates."}}
    summary_path = root / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    csv_path = root / "comparison_replicates.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps({"inputs_sha256": {str(path): _digest(path) for path in (population_csv, model_path, poi_csv, config_path)},
                                        "agent_ids": sorted(ids, key=int), "seeds": seeds, "days": days,
                                        "outlets": [outlet.__dict__ for outlet in outlets],
                                        "sampled_outlets": [outlet.__dict__ for outlet in simulated_outlets]}, indent=2), encoding="utf-8")
    table = "".join(f"<tr><td>{html.escape(name.replace('_', ' '))}</td><td>{item['without_plan']['mean']:.2f} ± {item['without_plan']['sd']:.2f}</td><td>{item['with_plan']['mean']:.2f} ± {item['with_plan']['sd']:.2f}</td><td>{item['paired_difference_with_minus_without']['mean']:+.2f} ± {item['paired_difference_with_minus_without']['sd']:.2f}</td></tr>" for name, item in sorted(metrics.items()))
    report = root / "infection_comparison.html"
    report.write_text("<!doctype html><html><meta charset='utf-8'><title>Plan versus no plan: infection</title><style>body{background:#10141f;color:#e5e7eb;font:16px system-ui;padding:30px}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #434454}h1{color:#bb86e0}</style><h1>Infection with and without the plan</h1>"
                      + f"<p>{len(ids):,} simulated agents; {days} days; {len(seeds)} paired seeds. Values are means ± sample standard deviations.</p><table><tr><th>Metric</th><th>Without plan</th><th>With plan</th><th>With − without</th></tr>{table}</table>"
                      + "".join(f"<p>{html.escape(value)}</p>" for value in summary["assumptions"].values()) + "</html>", encoding="utf-8")
    return {"summary": summary_path, "replicates": csv_path, "manifest": manifest_path, "report": report}
