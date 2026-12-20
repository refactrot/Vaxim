import csv
import json

import pytest

from vaxim.abm import comparison
from vaxim.abm.vaccination import VaccinationBehaviorModel, VaccinationOutlet
from vaxim.abm import Agent, Building
from vaxim.abm.runner import write_ticks
from tests.test_abm import _write_fixture_inputs, config


def test_matched_zero_capacity_arms_are_identical_and_reproducible(tmp_path, monkeypatch):
    population, pois = _write_fixture_inputs(tmp_path)
    model = tmp_path / "model.json"
    model.write_text(json.dumps(VaccinationBehaviorModel(
        features=["intercept"], coefficients=[100], posterior_std=[0],
        campaign_horizon_days=2, training_rows=2, observed_rate=1, seed=1,
    ).to_dict()), encoding="utf-8")
    monkeypatch.setattr(comparison, "load_config", lambda: {**config(), "infectious_start_rate": .5})
    monkeypatch.setattr(comparison, "_apply_cbsa_calibration", lambda *a, **k: None)
    paths = comparison.compare_infection(str(population), str(model), str(pois),
        [VaccinationOutlet("s", "site", -122, 47, 10, daily_capacities=(0, 0))],
        tmp_path / "experiment", days=2, seeds=[2, 7], sample_size=2)
    summary = json.loads(paths["summary"].read_text())
    assert summary["paired_runs"] == 2 and summary["agents_per_arm"] == 2
    for metric in summary["metrics"].values():
        assert metric["paired_difference_with_minus_without"] == {"mean": 0, "sd": 0}
    assert summary["metrics"]["new_infection_events"]["relative_mean_change_percent"] is None
    for seed in (2, 7):
        for arm in ("without_plan", "with_plan"):
            seird = next((tmp_path / "experiment" / f"seed_{seed}" / arm).glob("*seird*.csv"))
            rows = list(csv.DictReader(seird.open()))
            assert all(sum(int(row[field]) for field in ("susceptible", "exposed", "infectious", "recovered", "dead")) == 2 for row in rows)
            assert int(rows[-1]["cumulative_infection_events"]) == int(rows[0]["initial_infectious"]) + sum(int(row["new_exposures"]) for row in rows)
    manifest = json.loads(paths["manifest"].read_text())
    assert manifest["seeds"] == [2, 7] and len(manifest["agent_ids"]) == 2
    assert len(manifest["inputs_sha256"]) == 4


def test_route_daily_capacity_is_zero_on_unvisited_days(tmp_path):
    route = tmp_path / "route.json"
    route.write_text(json.dumps({"start_date": "2026-09-01", "trips": [
        {"date": "2026-09-01", "stops": [{"stop_id": "stop:s#visit-1", "doses_delivered": 7}]},
        {"date": "2026-09-01", "stops": [{"stop_id": "stop:s#visit-2", "doses_delivered": 3}]},
        {"date": "2026-09-03", "stops": [{"stop_id": "stop:s", "doses_delivered": 4}]},
    ]}))
    outlets = comparison.scheduled_outlets([VaccinationOutlet("s", "site", -122, 47, 100)], route, 3)
    assert [outlets[0].capacity_on(day) for day in range(3)] == [10, 0, 4]


def test_sample_capacity_preserves_fractional_doses_across_days():
    outlet = VaccinationOutlet("s", "site", -122, 47, 100, daily_capacities=(10, 0, 10, 10))
    sampled = comparison.sample_outlets([outlet], 4, .15)[0]
    capacities = [sampled.capacity_on(day) for day in range(4)]
    assert capacities[1] == 0
    assert sum(capacities) == round(30 * .15)


def test_comparison_rejects_duplicate_seeds_before_running(tmp_path):
    with pytest.raises(ValueError, match="distinct seeds"):
        comparison.compare_infection("missing", "missing", "missing", [], tmp_path, days=2, seeds=[1, 1])


def test_incidence_counts_actual_transmissions(tmp_path):
    settings = {**config(), "infectious_start_rate": .2, "infection_chance": 1,
                "infection_duration_days": [14, 14]}
    agents = [Agent(i, "nonworker", "home", None, None, 0) for i in range(10)]
    counts = tmp_path / "seird.csv"
    write_ticks(tmp_path / "ticks.csv", agents, [], {"home": Building("home", "home", -122, 47)},
                1, settings, seird_path=counts)
    summary = comparison.summarize_series(counts, 60)
    assert summary["new_infection_events"] == 8
    assert summary["ever_infected"] == 10
    assert sum(summary[f"final_{key}"] for key in ("susceptible", "exposed", "infectious", "recovered", "dead")) == 10

