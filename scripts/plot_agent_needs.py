"""Plot one Riverside agent's needs using the existing scheduler and default Matplotlib style."""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vaxim.abm.model import FLEXIBLE, NeedScheduler
from vaxim.abm.runner import load_config, read_agents


class ObservedNeeds(dict):
    """Observe the scheduler's existing satisfaction assignments without changing them."""

    def __init__(self, values, scheduler):
        super().__init__(values)
        self.scheduler = scheduler

    def __setitem__(self, category, value):
        observer = self.scheduler
        if not observer.updating and value < self[category]:
            # The scheduler skips accumulation during this trip and activity.
            observer.record(observer.completion_minute, self, "before completion")
            super().__setitem__(category, value)
            observer.record(observer.completion_minute, self, f"completed {category}")
        else:
            super().__setitem__(category, value)


class ObservedScheduler(NeedScheduler):
    def __init__(self, *args):
        super().__init__(*args)
        self.rows = []
        self.updating = False
        self.completion_minute = 0

    def record(self, minute, needs, event):
        self.rows.append({"absolute_minute": minute, **dict(needs), "event": event})

    def update_needs(self, agent, absolute_minute):
        self.record(agent.last_need_update, agent.needs, "start accumulation")
        self.updating = True
        try:
            super().update_needs(agent, absolute_minute)
        finally:
            self.updating = False
        self.record(absolute_minute, agent.needs, "end accumulation")

    def _append_leg(self, *args, **kwargs):
        result = super()._append_leg(*args, **kwargs)
        _, kind, arrival = result
        if kind in FLEXIBLE:
            self.completion_minute = arrival + int(self.config["dwell_minutes"][kind])
        return result


def main():
    output = ROOT / "output" / "agent_need_plot"
    output.mkdir(parents=True, exist_ok=True)
    config = load_config()
    profile = ROOT / "output/calibration/nhts_2017_cbsa_40140_need_scheduler.json"
    config.update(json.loads(profile.read_text(encoding="utf-8"))["best"]["parameters"])
    with contextlib.redirect_stdout(io.StringIO()):
        agents, buildings = read_agents(
            ROOT / "data/Riverside_CA_synthetic_population.csv",
            ROOT / "data/web/mobility/Riverside_CA_pois.csv",
            config,
            agent_ids={"32"},
        )
    agent = agents[0]
    baseline_agent = copy.deepcopy(agent)
    baseline = NeedScheduler(buildings, config, int(config["seed"]))
    baseline.build_day(baseline_agent, 0)
    expected_legs = baseline.build_day(baseline_agent, 1)

    # Warm up the first day, then display the second day from midnight to midnight.
    NeedScheduler(buildings, config, int(config["seed"])).build_day(agent, 0)
    NeedScheduler(buildings, config, int(config["seed"])).update_needs(agent, 1440)
    scheduler = ObservedScheduler(buildings, config, int(config["seed"]))
    agent.needs = ObservedNeeds(agent.needs, scheduler)
    scheduler.record(1440, agent.needs, "midnight")
    legs = scheduler.build_day(agent, 1)
    assert legs == expected_legs, "Observation changed the daily schedule"
    assert all(abs(agent.needs[c] - baseline_agent.needs[c]) < 1e-12 for c in FLEXIBLE)
    # The daily scheduler ends at bedtime; apply its accumulation rule to midnight.
    scheduler.update_needs(agent, 2880)
    assert all(a["absolute_minute"] <= b["absolute_minute"] for a, b in zip(scheduler.rows, scheduler.rows[1:]))
    completed = {r["event"].removeprefix("completed ") for r in scheduler.rows if r["event"].startswith("completed ")}
    assert completed == set(FLEXIBLE)

    plt.style.use("default")
    fig, ax = plt.subplots()
    hours = [(row["absolute_minute"] - 1440) / 60 for row in scheduler.rows]
    for category in FLEXIBLE:
        ax.plot(hours, [row[category] for row in scheduler.rows], label=category.capitalize())
    ax.set(xlabel="Time of day", ylabel="Need value", title="Activity Needs Over One Day", xlim=(0, 24))
    ax.set_xticks(range(0, 25, 4), [f"{hour:02d}:00" for hour in range(0, 25, 4)])
    ax.set_ylim(bottom=0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "agent_32_day_2_needs.png", dpi=150)
    fig.savefig(output / "agent_32_day_2_needs.svg")
    plt.close(fig)
    with (output / "agent_32_day_2_needs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["hour", *FLEXIBLE, "event"])
        writer.writeheader()
        for hour, row in zip(hours, scheduler.rows):
            writer.writerow({"hour": hour, **{c: row[c] for c in FLEXIBLE}, "event": row["event"]})
    metadata = {
        "agent_id": 32, "day": 2, "seed": config["seed"], "config": config,
        "calibration_profile": str(profile),
        "notes": [
            "Actual scheduler decisions; continuous accumulation shown between updates.",
            "Home, workplace and schools have no numeric need state in this model.",
            "The existing scheduler skips need accumulation during flexible travel and dwell.",
            "Bedtime-to-midnight accumulation is extended using the same hourly rates.",
            "retain_excess_need is enabled: completion subtracts the threshold rather than resetting to zero.",
            "Agent chosen to show all three flexible activity completions on a single day.",
        ],
        "legs": [vars(leg) for leg in legs],
    }
    (output / "agent_32_day_2_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(output / "agent_32_day_2_needs.png")
    print("Verified: observed schedule and end-of-day needs match the unmodified scheduler.")


if __name__ == "__main__":
    main()
