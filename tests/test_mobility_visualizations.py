import csv

from vaxim.deployment.visualizations import generate_nhts_mobility_validation


def _write_csv(path, fields, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_generate_nhts_mobility_validation_writes_png_and_audit_json(tmp_path):
    chains = tmp_path / "weekly_trip_chains.csv"
    legs = tmp_path / "weekly_trip_legs.csv"
    persons = tmp_path / "perpub.csv"
    trips = tmp_path / "trippub.csv"
    _write_csv(chains, ["agent_id", "day_index", "day_type", "donor_id", "trip_count", "complete_chain"], [{"agent_id": "a", "day_index": "0", "day_type": "weekday", "donor_id": "1-01", "trip_count": "2", "complete_chain": "home->workplace->home"}])
    _write_csv(legs, ["agent_id", "day_index", "day_type", "trip_number", "donor_id", "origin_poi_id", "destination_poi_id", "origin_category", "destination_category", "departure_minute", "arrival_minute", "distance_km", "estimated_travel_minutes"], [{"agent_id": "a", "day_index": "0", "day_type": "weekday", "trip_number": "1", "donor_id": "1-01", "origin_poi_id": "home:h", "destination_poi_id": "osm:1", "origin_category": "home", "destination_category": "workplace", "departure_minute": "480", "arrival_minute": "510", "distance_km": "2", "estimated_travel_minutes": "4"}, {"agent_id": "a", "day_index": "0", "day_type": "weekday", "trip_number": "2", "donor_id": "1-01", "origin_poi_id": "osm:1", "destination_poi_id": "home:h", "origin_category": "workplace", "destination_category": "home", "departure_minute": "1020", "arrival_minute": "1050", "distance_km": "2", "estimated_travel_minutes": "4"}])
    _write_csv(persons, ["HOUSEID", "PERSONID", "HH_CBSA", "R_AGE", "TRAVDAY", "WORKER", "SCHTYP", "WTPERFIN"], [{"HOUSEID": "1", "PERSONID": "01", "HH_CBSA": "16980", "R_AGE": "35", "TRAVDAY": "02", "WORKER": "01", "SCHTYP": "-1", "WTPERFIN": "1"}])
    _write_csv(trips, ["HOUSEID", "PERSONID", "WHYFROM", "WHYTO", "STRTTIME", "ENDTIME", "TRPMILES"], [{"HOUSEID": "1", "PERSONID": "01", "WHYFROM": "01", "WHYTO": "03", "STRTTIME": "0800", "ENDTIME": "0830", "TRPMILES": "2"}, {"HOUSEID": "1", "PERSONID": "01", "WHYFROM": "03", "WHYTO": "01", "STRTTIME": "1700", "ENDTIME": "1730", "TRPMILES": "2"}])

    output = generate_nhts_mobility_validation(chains, nhts_persons_csv=persons, nhts_trips_csv=trips, cbsa="16980")

    assert output.is_file() and output.stat().st_size > 0
    assert output.with_suffix(".json").is_file()
