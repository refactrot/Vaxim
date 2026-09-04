import csv
import json

from vaxim.mobility.weekly_trip_assignment import assign_weekly_trip_chains, build_poi_catalog, load_nhts_donor_days, stratified_population_sample, vaccine_probability


def _csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def test_weekly_assignment_uses_real_osm_pois_and_all_week_days(tmp_path):
    osm = tmp_path / "activity.json"
    osm.write_text(json.dumps({"elements": [
        {"type": "node", "id": 1, "lat": 41.0, "lon": -87.0, "tags": {"amenity": "restaurant", "capacity": "20"}},
        {"type": "node", "id": 2, "lat": 41.01, "lon": -87.01, "tags": {"office": "company"}},
        {"type": "node", "id": 3, "lat": 41.02, "lon": -87.02, "tags": {"shop": "supermarket"}},
    ]}))
    pois = tmp_path / "pois.csv"; build_poi_catalog(osm, pois)
    population = tmp_path / "population.csv"
    _csv(population, ["agent_id", "role", "home_id", "home_longitude", "home_latitude"], [{"agent_id": "a", "role": "worker", "home_id": "h", "home_longitude": "-87.03", "home_latitude": "41.03"}])
    people = tmp_path / "people.csv"
    _csv(people, ["HOUSEID", "PERSONID", "HH_CBSA", "R_AGE", "TRAVDAY", "WORKER", "SCHTYP", "WTPERFIN"], [{"HOUSEID": "1", "PERSONID": "1", "HH_CBSA": "16980", "R_AGE": "35", "TRAVDAY": "2", "WORKER": "1", "SCHTYP": "-1", "WTPERFIN": "2"}, {"HOUSEID": "2", "PERSONID": "1", "HH_CBSA": "16980", "R_AGE": "35", "TRAVDAY": "1", "WORKER": "1", "SCHTYP": "-1", "WTPERFIN": "2"}])
    trips = tmp_path / "trips.csv"
    _csv(trips, ["HOUSEID", "PERSONID", "WHYFROM", "WHYTO", "STRTTIME", "ENDTIME", "TRPMILES"], [{"HOUSEID": "1", "PERSONID": "1", "WHYFROM": "1", "WHYTO": "3", "STRTTIME": "800", "ENDTIME": "830", "TRPMILES": "4"}, {"HOUSEID": "1", "PERSONID": "1", "WHYFROM": "3", "WHYTO": "1", "STRTTIME": "1700", "ENDTIME": "1730", "TRPMILES": "4"}, {"HOUSEID": "2", "PERSONID": "1", "WHYFROM": "1", "WHYTO": "13", "STRTTIME": "1100", "ENDTIME": "1130", "TRPMILES": "1"}])
    outputs = assign_weekly_trip_chains(population, pois, people, trips, cbsa="16980", output_dir=tmp_path / "result")
    with outputs["chains"].open() as handle: chains = list(csv.DictReader(handle))
    with outputs["legs"].open() as handle: legs = list(csv.DictReader(handle))
    with outputs["visits"].open() as handle: visits = list(csv.DictReader(handle))
    assert len(chains) == 7 and {row["day_type"] for row in chains} == {"weekday", "weekend"}
    assert legs and all(row["destination_poi_id"].startswith(("osm:", "home:")) for row in legs)
    assert len(visits) == len(legs) and all(int(row["departure_minute"]) >= int(row["arrival_minute"]) for row in visits)


def test_nhts_loader_falls_back_to_national_pool(tmp_path):
    people = tmp_path / "people.csv"
    _csv(people, ["HOUSEID", "PERSONID", "HH_CBSA", "R_AGE", "TRAVDAY", "WORKER", "SCHTYP", "WTPERFIN"], [{"HOUSEID": "1", "PERSONID": "1", "HH_CBSA": "XXXXX", "R_AGE": "35", "TRAVDAY": "2", "WORKER": "1", "SCHTYP": "-1", "WTPERFIN": "2"}])
    trips = tmp_path / "trips.csv"
    _csv(trips, ["HOUSEID", "PERSONID", "WHYFROM", "WHYTO", "STRTTIME", "ENDTIME", "TRPMILES"], [{"HOUSEID": "1", "PERSONID": "1", "WHYFROM": "1", "WHYTO": "3", "STRTTIME": "800", "ENDTIME": "830", "TRPMILES": "4"}])
    pools = load_nhts_donor_days(people, trips, "27140")
    assert pools[("weekday", "worker")]


def test_stratified_sample_preserves_population_weight_and_adds_vaccine_propensity(tmp_path):
    population = tmp_path / "population.csv"
    rows = [
        {"agent_id": str(index), "tract_geoid": "west" if index < 6 else "east", "age_group": "18-29" if index < 6 else "65_plus", "sex": "female", "race_ethnicity": "group-a" if index < 6 else "group-b", "health_insured": "0" if index < 6 else "1", "vaccinated": "0" if index < 6 else "1"}
        for index in range(10)
    ]
    _csv(population, list(rows[0]), rows)
    sampled = stratified_population_sample(population, 4, seed=7)
    assert len(sampled) == 4
    assert sum(float(row["population_weight"]) for row in sampled) == 10
    assert {row["tract_geoid"] for row in sampled} == {"west", "east"}
    assert all(0.02 <= float(row["vaccine_probability"]) <= 0.98 for row in sampled)
    assert vaccine_probability(rows[-1]) > vaccine_probability(rows[0])
