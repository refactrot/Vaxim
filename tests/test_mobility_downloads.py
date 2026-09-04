import zipfile
import csv

from vaxim.preprocessing.data_downloader import DatasetDownloader


def test_download_nhts_extracts_required_tables_under_county_cache(tmp_path, monkeypatch):
    archive = tmp_path / "nhts.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("CSV/PERPUB.CSV", "HOUSEID,PERSONID\n1,01\n")
        handle.writestr("CSV/TRIPPUB.CSV", "HOUSEID,PERSONID\n1,01\n")
    downloader = DatasetDownloader(tmp_path / "data")
    monkeypatch.setattr(downloader, "_download", lambda *args, **kwargs: archive)

    paths = downloader.download_nhts_2017(county="Cook County", state="il")

    assert paths["nhts_persons"].read_text() == "HOUSEID,PERSONID\n1,01\n"
    assert paths["nhts_trips"].read_text() == "HOUSEID,PERSONID\n1,01\n"
    assert "Cook_County_IL" in str(paths["nhts_persons"])


def test_activity_download_splits_overpass_queries_and_deduplicates(tmp_path, monkeypatch):
    downloader = DatasetDownloader(tmp_path / "data")
    queries = []
    monkeypatch.setattr(downloader, "_resolve_osm_boundary_filter", lambda *args, **kwargs: "(area:3600122576)")
    def request(query):
        queries.append(query)
        return {"elements": [{"type": "node", "id": 1, "lat": 1, "lon": 2, "tags": {"shop": "books"}}]}
    monkeypatch.setattr(downloader, "_request_overpass_json", request)

    result = downloader.download_osm_activity_locations(county="Cook County", state="IL")

    assert len(queries) == 7
    assert all("(area:3600122576)" in query for query in queries)
    assert len(__import__("json").loads(result.read_text())["elements"]) == 1


def test_parking_download_excludes_garages_and_writes_locations_csv(tmp_path, monkeypatch):
    downloader = DatasetDownloader(tmp_path / "data")
    queries = []
    monkeypatch.setattr(downloader, "_resolve_osm_boundary_filter", lambda *args, **kwargs: "(area:3600122576)")

    def request(query):
        queries.append(query)
        return {"elements": [
            {"type": "way", "id": 2, "center": {"lat": 1, "lon": 2}, "tags": {"amenity": "parking", "name": "Lot", "parking": "surface"}},
            {"type": "node", "id": 1, "lat": 3, "lon": 4, "tags": {"amenity": "parking", "name": "Node Lot"}},
        ]}

    monkeypatch.setattr(downloader, "_request_overpass_json", request)
    result = downloader.download_osm_parking_locations(county="Cook County", state="IL")

    assert '["amenity"="parking"]["parking"!="garage"]' in queries[0]
    assert '["parking"!="multi-storey"]["parking"!="underground"]["building"!="parking"]' in queries[0]
    with result.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["source_id"] for row in rows] == ["OSM:node/1", "OSM:way/2"]
    assert rows[1]["latitude"] == "1.0"


def test_healthcare_download_includes_vaccination_relevant_tags(tmp_path, monkeypatch):
    downloader = DatasetDownloader(tmp_path / "data")
    queries = []
    monkeypatch.setattr(downloader, "_resolve_osm_boundary_filter", lambda *args, **kwargs: "(area:3600122576)")

    def request(query):
        queries.append(query)
        return {"elements": [{"type": "node", "id": 1, "lat": 1, "lon": 2, "tags": {"healthcare": "clinic"}}]}

    monkeypatch.setattr(downloader, "_request_overpass_json", request)
    hrsa = tmp_path / "hrsa.csv"
    hrsa.write_text("Site State Abbreviation,Complete County Name\n", encoding="utf-8")
    monkeypatch.setattr(downloader, "_download", lambda *args, **kwargs: hrsa)
    result = downloader.download_osm_healthcare_locations(county="Cook County", state="IL")

    assert '"amenity"~"^(clinic|doctors|hospital|pharmacy)$"' in queries[0]
    assert '"healthcare"~"^(clinic|doctor|hospital|pharmacy|nurse|community_health_worker)$"' in queries[0]
    assert list(csv.DictReader(result.open(encoding="utf-8")))[0]["healthcare"] == "clinic"
