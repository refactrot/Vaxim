"""Static tract choropleths for uptake-model validation artifacts."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from shapely import wkb


def _midpoint(value: object) -> float | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if text == "70%+": return 85.0
    if text == "<20%": return 10.0
    low, high = text.rstrip("%").split("-")
    return (float(low) + float(high)) / 2


def _write(frame: pd.DataFrame, value: str, title: str, note: str, output: Path) -> Path:
    cmap = mpl.colormaps["Purples"].copy(); cmap.set_bad("#e5e7eb")
    figure, axis = plt.subplots(figsize=(10, 10), facecolor="white")
    normalizer = mpl.colors.Normalize(vmin=0, vmax=90)
    for geometry, rate in zip(frame.geometry, frame[value]):
        if geometry is None or geometry.is_empty: continue
        color = "#e5e7eb" if pd.isna(rate) else cmap(normalizer(rate))
        for polygon in getattr(geometry, "geoms", [geometry]):
            x, y = polygon.exterior.xy
            axis.fill(x, y, color=color, linewidth=.16, edgecolor="#ffffff")
    axis.set_aspect("equal"); axis.set_axis_off()
    axis.set_title(title, fontsize=17, weight="bold", pad=14)
    axis.text(.5, -.025, note, transform=axis.transAxes, ha="center", va="top", fontsize=9, color="#475569", wrap=True)
    colorbar = figure.colorbar(mpl.cm.ScalarMappable(norm=normalizer, cmap=cmap), ax=axis, fraction=.035, pad=.01)
    colorbar.set_label("First-dose uptake (%)", fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight"); plt.close(figure)
    return output


def render_uptake_validation_maps(*, tract_csv: str | Path, events_csv: str | Path, population_csv: str | Path, output_dir: str | Path) -> dict[str, Path]:
    """Render comparable purple ABM and observed tract uptake PNGs.

    ``observed`` is the published binned snapshot; ``abm`` is mean campaign
    uptake across the event-file seeds. Callers must state their dates clearly.
    """
    tracts = pd.read_csv(tract_csv, dtype={"census_tract_geoid": str})
    events = pd.read_csv(events_csv, dtype={"tract_geoid": str})
    population = pd.read_csv(population_csv, dtype={"tract_geoid": str})
    tracts["geometry"] = tracts["the_geom"].map(lambda value: wkb.loads(bytes.fromhex(value)) if isinstance(value, str) and value else None)
    tracts["observed_first_dose_pct"] = tracts["dose1_percent_range"].map(_midpoint)
    denominator = population.groupby("tract_geoid").size()
    delivered = events.loc[events["outcome"].eq("dedicated_trip")].groupby("tract_geoid").size().div(events["seed"].nunique())
    tracts["abm_campaign_first_dose_pct"] = tracts["census_tract_geoid"].map(delivered.div(denominator).mul(100))
    # Geographic vintages do not align perfectly: retain only tracts for which
    # the synthetic population supplies an ABM denominator in *both* panels.
    # A blank polygon therefore has the same meaning in each map.
    comparable = tracts.loc[tracts["abm_campaign_first_dose_pct"].notna()].copy()
    root = Path(output_dir)
    return {
        "abm": _write(comparable, "abm_campaign_first_dose_pct", "Philadelphia ABM mean campaign uptake", "Mean new first-dose uptake across nine uptake-only ABM seeds, March 3–May 25, 2021. Shared geographic comparison tracts only; darker purple = higher modeled uptake.", root / "philadelphia_abm_tract_uptake.png"),
        "observed": _write(comparable, "observed_first_dose_pct", "Philadelphia observed tract first-dose uptake", "City published tract snapshot (2024), displayed as the midpoint of its reported uptake bins. Shared geographic comparison tracts only; darker purple = higher observed uptake.", root / "philadelphia_observed_tract_uptake.png"),
    }
