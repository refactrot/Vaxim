from __future__ import annotations

import csv
import json
from pathlib import Path

from vaxim.abm.vaccination import VaccinationOutlet, _access_adjusted_hazard, _choice, _open_site_access_score, load_vaccination_behavior, simulate_vaccination_uptake, train_vaccination_behavior
from vaxim.preprocessing.historical_vaccination import allocation_rows_to_outlets, healthcare_inventory_to_outlets
from vaxim.deployment.visualizations import generate_abm_uptake_map, generate_straight_line_mobility_webgl_map


def _population(path: Path) -> Path:
    fields = ["agent_id", "home_longitude", "home_latitude", "vaccinated", "age_group", "sex", "race_ethnicity", "health_insured", "role", "tract_geoid"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        writer.writerows([
            {"agent_id": "1", "home_longitude": "-122", "home_latitude": "47", "vaccinated": "0", "age_group": "18-29", "sex": "female", "race_ethnicity": "a", "health_insured": "0", "role": "worker", "tract_geoid": "1"},
            {"agent_id": "2", "home_longitude": "-122.01", "home_latitude": "47", "vaccinated": "1", "age_group": "65+", "sex": "male", "race_ethnicity": "b", "health_insured": "1", "role": "nonworker", "tract_geoid": "2"},
            {"agent_id": "3", "home_longitude": "-122.02", "home_latitude": "47", "vaccinated": "0", "age_group": "65+", "sex": "female", "race_ethnicity": "a", "health_insured": "1", "role": "worker", "tract_geoid": "1"},
        ])
    return path


def test_trained_behavior_model_has_bounded_daily_hazard(tmp_path: Path) -> None:
    population = _population(tmp_path / "population.csv")
    paths = train_vaccination_behavior(population, tmp_path / "behavior", campaign_horizon_days=10, seed=4)
    model = load_vaccination_behavior(paths["model"])
    assert 0 <= model.daily_hazard({"age_group": "65+", "sex": "female", "race_ethnicity": "a", "health_insured": "1", "role": "worker"}) <= 1
    report = json.loads(paths["report"].read_text(encoding="utf-8"))
    assert "Synthetic behavioral scenario" in report["caveat"]


def test_uptake_simulation_writes_capacity_and_demographic_outputs(tmp_path: Path) -> None:
    population = _population(tmp_path / "population.csv")
    model = train_vaccination_behavior(population, tmp_path / "behavior", campaign_horizon_days=2, seed=1)["model"]
    paths = simulate_vaccination_uptake(
        population, model,
        [VaccinationOutlet("van-a", "van", -122.0, 47.0, 1), VaccinationOutlet("depot-a", "depot", -122.04, 47.0, 1)],
        tmp_path / "uptake", days=2, seeds=[3, 4],
    )
    with paths["events"].open(newline="", encoding="utf-8") as handle:
        assert set(csv.DictReader(handle).fieldnames or ()) >= {"outlet_id", "outlet_kind", "outcome", "home_latitude", "home_longitude"}
    summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
    assert "unmet_capacity" in summary["metrics"]
    assert "vaccinations_by_demographic" in summary
    assert "Synthetic behavioral scenario" in summary["caveat"]
    assert "site_capacity" in summary
    page = generate_abm_uptake_map(paths["events"], paths["summary"])
    assert page.is_file()
    assert "Simulated home-to-site uptake" in page.read_text(encoding="utf-8")


def test_public_provider_allocations_become_exact_daily_supply_profile(tmp_path: Path) -> None:
    allocations = tmp_path / "provider_allocations.csv"
    allocations.write_text(
        "outlet_id,label,address,week_start,weekly_allocation,longitude,latitude,federal_allocation,source\n"
        "pa_allocation_test,Example Clinic,1 Example St,2021-03-03,10,-75.1,40.0,false,PA weekly first-dose provider allocation\n",
        encoding="utf-8",
    )
    outlets = allocation_rows_to_outlets(
        allocations, campaign_start="2021-03-03", campaign_end="2021-03-11",
    )
    assert len(outlets) == 1
    outlet = outlets[0]
    assert outlet.total_capacity(9) == 10
    assert sum(outlet.capacity_on(day) for day in range(7)) == 10
    assert outlet.capacity_on(7) == 0


def test_healthcare_inventory_selects_likely_vaccine_providers_with_tiered_proxy_capacity(tmp_path: Path) -> None:
    inventory = tmp_path / "healthcare.csv"
    inventory.write_text(
        "source_id,source,name,latitude,longitude,amenity,healthcare\n"
        "hospital-1,OSM,Example Hospital,40.0,-75.0,hospital,hospital\n"
        "pharmacy-1,OSM,Example Pharmacy,40.1,-75.1,pharmacy,pharmacy\n"
        "hrsa-1,HRSA,Example Health Center,40.2,-75.2,clinic,health_center\n"
        "doctor-1,OSM,Example Doctor,40.3,-75.3,doctors,doctor\n",
        encoding="utf-8",
    )
    outlets = healthcare_inventory_to_outlets(
        inventory, campaign_start="2021-03-03", campaign_end="2021-03-05",
    )
    assert len(outlets) == 3
    assert all(outlet.outlet_id.startswith("healthcare_proxy_") for outlet in outlets)
    assert {outlet.daily_capacity for outlet in outlets} == {300, 800, 175}
    assert all(outlet.total_capacity(3) == 3 * outlet.daily_capacity for outlet in outlets)


def test_choice_uses_persisted_distance_prior() -> None:
    outlets = [
        VaccinationOutlet("near", "depot", -75.0, 40.0, 1),
        VaccinationOutlet("far", "depot", -76.0, 40.0, 1),
    ]
    selected, _, _ = _choice(
        outlets, {"home_longitude": "-75.0", "home_latitude": "40.0"}, __import__("random").Random(4),
        {"near": 1, "far": 1}, {"distance_km_mean": -10.0, "distance_km_std": 0.0},
    )
    assert selected is not None and selected.outlet_id == "near"


def test_nearby_open_site_uplift_changes_only_nearby_hazard() -> None:
    base = __import__("numpy").array([0.1, 0.1])
    adjusted = _access_adjusted_hazard(
        base, __import__("numpy").array([0.0, 100.0]),
        {"nearby_site_uplift_log_odds": 1.0, "nearby_site_decay_km": 3.0},
    )
    assert adjusted[0] > base[0]
    assert abs(adjusted[1] - base[1]) < 1e-10


def test_access_proxy_weight_weakens_local_site_signal() -> None:
    homes_lon, homes_lat = __import__("numpy").array([-75.0]), __import__("numpy").array([40.0])
    confirmed = _open_site_access_score(
        homes_lon, homes_lat, (VaccinationOutlet("confirmed", "depot", -75.0, 40.0, 1),), 1.0,
    )
    proxy = _open_site_access_score(
        homes_lon, homes_lat, (VaccinationOutlet("proxy", "depot", -75.0, 40.0, 1, access_weight=.2),), 1.0,
    )
    assert confirmed[0] == 1.0
    assert proxy[0] == .2


def test_straight_line_mobility_map_uses_prepared_schedule(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    legs = tmp_path / "legs.csv"
    pois = tmp_path / "pois.csv"
    sample.write_text("agent_id,home_longitude,home_latitude\nagent-1,-90.30,32.30\n", encoding="utf-8")
    pois.write_text("poi_id,category,longitude,latitude\nwork-1,workplace,-90.20,32.40\n", encoding="utf-8")
    legs.write_text("agent_id,day_index,origin_poi_id,destination_poi_id,origin_category,destination_category,departure_minute,arrival_minute\nagent-1,0,home:agent-1,work-1,home,workplace,480,510\n", encoding="utf-8")
    page = generate_straight_line_mobility_webgl_map(legs, sample, pois, output_path=tmp_path / "mobility.html")
    content = page.read_text(encoding="utf-8")
    assert "Weekly mobility activity" in content
    assert "Pannable and scroll-zoomable weekly mobility map" in content
    assert "window.__weeklyMobilityData" in content
    payload = page.with_name("mobility_data.js")
    assert payload.is_file()
    assert '"agent-1"' in payload.read_text(encoding="utf-8")
