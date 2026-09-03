"""Render observed and ABM Philadelphia tract uptake choropleths."""
from __future__ import annotations

import matplotlib as mpl
mpl.use("Agg")
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from shapely import wkb


ROOT = Path(__file__).resolve().parents[1]
OBSERVED = ROOT / "evaluation" / "data" / "philadelphia_uptake_validation"
RUN = ROOT / "evaluation" / "artifacts" / "Philadelphia_County_PA_uptake_validation"


def midpoint(value: object) -> float | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text == "70%+":
        return 85.0
    if text == "<20%":
        return 10.0
    low, high = text.rstrip("%").split("-")
    return (float(low) + float(high)) / 2


def draw(frame: pd.DataFrame, value: str, title: str, output: Path, *, note: str) -> None:
    cmap = mpl.colormaps["Blues"].copy()
    cmap.set_bad("#e5e7eb")
    fig, axis = plt.subplots(figsize=(10, 10), facecolor="white")
    norm = mpl.colors.Normalize(vmin=0, vmax=90)
    for geometry, rate in zip(frame.geometry, frame[value]):
        if geometry is None or geometry.is_empty:
            continue
        color = "#e5e7eb" if pd.isna(rate) else cmap(norm(rate))
        for polygon in getattr(geometry, "geoms", [geometry]):
            x, y = polygon.exterior.xy
            axis.fill(x, y, color=color, linewidth=0.16, edgecolor="#ffffff")
    axis.set_aspect("equal")
    axis.set_axis_off()
    axis.set_title(title, fontsize=17, weight="bold", pad=14)
    axis.text(0.5, -0.025, note, transform=axis.transAxes, ha="center", va="top", fontsize=9, color="#475569", wrap=True)
    colorbar = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axis, fraction=0.035, pad=0.01)
    colorbar.set_label("First-dose uptake (%)", fontsize=10)
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    tracts = pd.read_csv(OBSERVED / "covid_vaccines_by_census_tract.csv", dtype={"census_tract_geoid": str})
    events = pd.read_csv(RUN / "uptake_ensemble" / "vaccination_uptake_events.csv", dtype={"tract_geoid": str})
    population = pd.read_csv(RUN / "philadelphia_pa_synthetic_population.csv", dtype={"tract_geoid": str})
    tracts["geometry"] = tracts["the_geom"].map(lambda value: wkb.loads(bytes.fromhex(value)) if isinstance(value, str) and value else None)
    tracts["observed_first_dose_pct"] = tracts["dose1_percent_range"].map(midpoint)
    denominator = population.groupby("tract_geoid").size()
    delivered = events.loc[events["outcome"].eq("dedicated_trip")].groupby("tract_geoid").size().div(events["seed"].nunique())
    tracts["abm_campaign_first_dose_pct"] = tracts["census_tract_geoid"].map(delivered.div(denominator).mul(100))
    draw(
        tracts, "abm_campaign_first_dose_pct", "Philadelphia ABM mean campaign uptake", RUN / "philadelphia_abm_tract_uptake.png",
        note="Mean new first-dose uptake across nine uptake-only ABM seeds, March 3–May 25, 2021. Darker blue = higher modeled uptake.",
    )
    draw(
        tracts, "observed_first_dose_pct", "Philadelphia observed tract first-dose uptake", RUN / "philadelphia_observed_tract_uptake.png",
        note="City published tract snapshot (2024), displayed as the midpoint of its reported uptake bins. Darker blue = higher observed uptake.",
    )


if __name__ == "__main__":
    main()
