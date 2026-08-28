"""Train Vaxim's Bayesian synthetic vaccination-uptake proxy model.

The input population's ``vaccinated`` column is a synthetic baseline label,
not observed vaccine administration or site-choice data.  The resulting model
is therefore suitable for clearly labelled scenario analysis only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Make this entry point work when invoked as ``python training/...py`` from
# either the repository root or an external working directory.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from vaxim.abm.vaccination import SYNTHETIC_CAVEAT, train_vaccination_behavior


def train_proxy(
    population_csv: str | Path,
    output_dir: str | Path,
    *,
    campaign_horizon_days: int = 30,
    seed: int = 0,
) -> dict[str, Path]:
    """Fit the proxy and write its model, training report, and provenance."""

    population = Path(population_csv).resolve()
    if not population.is_file():
        raise FileNotFoundError(f"Synthetic population CSV was not found: {population}")
    outputs = train_vaccination_behavior(
        population, output_dir, campaign_horizon_days=campaign_horizon_days, seed=seed,
    )
    manifest = Path(output_dir) / "training_manifest.json"
    manifest.write_text(json.dumps({
        "model_type": "Bayesian logistic synthetic vaccination-uptake proxy",
        "population_csv": str(population),
        "proxy_target": "synthetic_population.vaccinated",
        "campaign_horizon_days": campaign_horizon_days,
        "seed": seed,
        "model_file": Path(outputs["model"]).name,
        "training_report_file": Path(outputs["report"]).name,
        "caveat": SYNTHETIC_CAVEAT,
    }, indent=2), encoding="utf-8")
    return {**outputs, "manifest": manifest}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and save Vaxim's Bayesian synthetic vaccination-uptake proxy model."
    )
    parser.add_argument("--population", required=True, help="Synthetic population CSV containing the vaccinated proxy field")
    parser.add_argument("--output-dir", default="training/artifacts", help="Directory for the model and provenance artifacts")
    parser.add_argument("--campaign-horizon-days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    paths = train_proxy(
        args.population, args.output_dir,
        campaign_horizon_days=args.campaign_horizon_days, seed=args.seed,
    )
    print("Saved Bayesian synthetic uptake proxy artifacts:")
    for name, path in paths.items():
        print(f"{name}: {Path(path).resolve()}")
    print(f"Caveat: {SYNTHETIC_CAVEAT}")


if __name__ == "__main__":
    main()
