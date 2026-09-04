"""Mobility plots for Vaxim generated artifacts."""
from __future__ import annotations
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vaxim.mobility.weekly_validation import validate_weekly_assignment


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
