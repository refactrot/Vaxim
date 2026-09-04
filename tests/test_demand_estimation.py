import csv

from vaxim.deployment.demand_estimation import estimate_mobile_van_demand, label_frontier_sites_with_nearest_pois


def _write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def test_demand_estimates_are_population_weighted_and_written_to_solutions(tmp_path):
    pois = tmp_path / "pois.csv"
    _write_csv(pois, ("poi_id", "longitude", "latitude"), [{"poi_id": "poi-a", "longitude": 0, "latitude": 0}])
    legs = tmp_path / "legs.csv"
    _write_csv(legs, ("agent_id", "origin_poi_id", "destination_poi_id"), [{"agent_id": "routine-agent", "origin_poi_id": "poi-a", "destination_poi_id": "poi-a"}])
    sample = tmp_path / "sample.csv"
    _write_csv(sample, ("agent_id", "home_longitude", "home_latitude", "population_weight", "vaccine_probability"), [
        {"agent_id": "routine-agent", "home_longitude": 2, "home_latitude": 2, "population_weight": 10, "vaccine_probability": 0.5},
        {"agent_id": "mua-agent", "home_longitude": 1, "home_latitude": 1, "population_weight": 20, "vaccine_probability": 0.25},
    ])
    routine = tmp_path / "routine.csv"
    _write_csv(routine, ("site_id", "longitude", "latitude", "radius_km"), [{"site_id": "routine-site", "longitude": 0, "latitude": 0, "radius_km": 0.1}])
    mua = tmp_path / "mua.csv"
    _write_csv(mua, ("site_id", "longitude", "latitude", "radius_km"), [{"site_id": "mua-site", "longitude": 1, "latitude": 1, "radius_km": 0.1}])
    output = estimate_mobile_van_demand(
        trip_legs_csv=legs, poi_csv=pois, sampled_population_csv=sample,
        routine_solution_csv=routine, mua_solution_csv=mua,
        output_csv=tmp_path / "demand.csv",
    )
    with output.open() as handle:
        estimates = {(row["fleet_type"], row["site_id"]): row for row in csv.DictReader(handle)}
    assert float(estimates[("routine", "routine-site")]["estimated_vaccine_users"]) == 5
    assert float(estimates[("mua", "mua-site")]["estimated_vaccine_users"]) == 5
    with routine.open() as handle:
        routine_row = next(csv.DictReader(handle))
    assert float(routine_row["represented_assigned_population"]) == 10


def test_frontier_labels_use_the_nearest_named_poi(tmp_path):
    poi, frontier = tmp_path / "pois.csv", tmp_path / "frontier.csv"
    _write_csv(poi, ("poi_id", "longitude", "latitude", "name"), [{"poi_id": "poi-1", "longitude": -90.1, "latitude": 32.1, "name": "Nearest Grocery"}])
    _write_csv(frontier, ("solution_id", "site_id", "longitude", "latitude"), [{"solution_id": "triangle_08", "site_id": "OSM:way/1", "longitude": -90.101, "latitude": 32.101}])

    label_frontier_sites_with_nearest_pois(frontier, poi)

    with frontier.open() as handle:
        row = next(csv.DictReader(handle))
    assert row["site_name"] == "Nearest Grocery"
    assert row["nearest_poi_id"] == "poi-1"
