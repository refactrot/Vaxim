"""HealthcareDownloads: internal implementation used by DatasetDownloader."""
from __future__ import annotations
import hashlib
import json
import math
import re
import csv
from pathlib import Path
from typing import Mapping
from .download_errors import DownloadError


class HealthcareDownloads:
    def download_hrsa_mua_polygons(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download current designated HRSA MUA/P polygons intersecting a county.

        The returned GeoJSON is queried against the county's Nominatim boundary,
        rather than matching the service-area name.  This includes designations
        whose names differ from the county name but whose geometry serves county
        residents.  A valid empty FeatureCollection is written when HRSA reports
        no currently designated MUA/P polygons for the county.
        """

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "hrsa" / f"{safe_name}_mua.geojson"
        if self._hrsa_mua_cache_is_valid(destination, overwrite):
            return destination

        boundary_results = self._query_nominatim(
            f"{county}, {state}, United States",
            cache_name=f"{county}_{state}_boundary",
            overwrite=overwrite,
        )
        county_geometry = next(
            (
                result.get("geojson")
                for result in boundary_results
                if isinstance(result, dict)
                and isinstance(result.get("geojson"), dict)
                and str(result["geojson"].get("type", "")) in {"Polygon", "MultiPolygon"}
            ),
            None,
        )
        esri_geometry = self._geojson_to_esri_polygon(county_geometry)
        if esri_geometry is None:
            raise DownloadError(f"Nominatim returned no usable county polygon for {county}, {state}")

        geometry_query = {
            "geometry": json.dumps(esri_geometry, separators=(",", ":")),
            "geometryType": "esriGeometryPolygon",
            "inSR": "4326",
            "spatialRel": "esriSpatialRelIntersects",
            "returnGeometry": "true",
            "outSR": "4326",
            "f": "geojson",
        }
        source = "HRSA MUA/P perimeter polygons"
        source_url = self.HRSA_MUA_PERIMETER_URL
        source_is_fallback = False
        source_snapshot_date: str | None = None
        try:
            primary_query = {
                **geometry_query,
                "where": (
                    f"STATE_FIPS_CODE='{self.STATE_FIPS[state]}' "
                    "AND STATUS_DESCRIPTION='Designated'"
                ),
                "outFields": (
                    "SOURCE_ID,SERVICE_AREA_NAME,DESIGNATION_TYPE_DESCRIPTION,"
                    "STATUS_DESCRIPTION,DESIGNATION_DT,UPDATE_DT"
                ),
            }
            response = self._request_json(self.HRSA_MUA_PERIMETER_URL, form=primary_query)
            features = self._arcgis_geojson_features(response, source="HRSA")
        except DownloadError as exc:
            print(f"HRSA MUA/P query failed ({exc}); using the ArcGIS snapshot fallback.")
            fallback_query = {
                **geometry_query,
                "where": (
                    f"PriStFips='{self.STATE_FIPS[state]}' "
                    "AND MuaStatD='Designated'"
                ),
                "outFields": (
                    "MuaSrcID,MuaSvcArNM,MuaDgnTypD,MuaStatD,MuaDgnDT,MuaUpdDt"
                ),
            }
            response = self._request_json(self.HRSA_MUA_FALLBACK_URL, form=fallback_query)
            fallback_features = self._arcgis_geojson_features(
                response, source="ArcGIS MUA/P snapshot fallback"
            )
            features = [self._normalize_mua_fallback_feature(feature) for feature in fallback_features]
            source = "ArcGIS Online mirror of HRSA MUA/P snapshot"
            source_url = self.HRSA_MUA_FALLBACK_URL
            source_is_fallback = True
            source_snapshot_date = self.HRSA_MUA_FALLBACK_SNAPSHOT_DATE

        payload = {
            "type": "FeatureCollection",
            "source": source,
            "source_url": source_url,
            "source_is_fallback": source_is_fallback,
            "source_snapshot_date": source_snapshot_date,
            "cache_version": self.HRSA_MUA_CACHE_VERSION,
            "query_succeeded": True,
            "county": county,
            "state": state,
            "features": features,
        }
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            partial.write_text(json.dumps(payload), encoding="utf-8")
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return destination

    def _hrsa_mua_cache_is_valid(self, destination: Path, overwrite: bool) -> bool:
        """Accept old populated caches and only explicitly confirmed empty caches."""

        if not self._is_cached(destination, overwrite):
            return False
        try:
            payload = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if not isinstance(payload, dict) or payload.get("type") != "FeatureCollection":
            return False
        features = payload.get("features")
        if not isinstance(features, list):
            return False
        # Previous code converted ArcGIS {"error": ...} responses into empty
        # FeatureCollections.  Do not trust an old empty cache unless a newer
        # downloader explicitly recorded that the query succeeded.
        return bool(features) or payload.get("query_succeeded") is True

    @staticmethod
    def _arcgis_geojson_features(payload: object, *, source: str) -> list[object]:
        """Validate an ArcGIS GeoJSON response without hiding service errors."""

        if not isinstance(payload, dict):
            raise DownloadError(f"{source} returned a non-object MUA/P response")
        error = payload.get("error")
        if isinstance(error, dict):
            code = error.get("code", "unknown")
            message = error.get("message", "unknown ArcGIS error")
            raise DownloadError(f"{source} ArcGIS error {code}: {message}")
        features = payload.get("features")
        if payload.get("type") != "FeatureCollection" or not isinstance(features, list):
            raise DownloadError(f"{source} returned malformed MUA/P GeoJSON")
        return features

    @staticmethod
    def _normalize_mua_fallback_feature(feature: object) -> object:
        """Translate the snapshot mirror's abbreviated fields to HRSA names."""

        if not isinstance(feature, dict):
            raise DownloadError("ArcGIS MUA/P snapshot returned a malformed feature")
        properties = feature.get("properties")
        if not isinstance(properties, dict):
            raise DownloadError("ArcGIS MUA/P snapshot feature has no properties")
        normalized = {
            "SOURCE_ID": properties.get("MuaSrcID"),
            "SERVICE_AREA_NAME": properties.get("MuaSvcArNM"),
            "DESIGNATION_TYPE_DESCRIPTION": properties.get("MuaDgnTypD"),
            "STATUS_DESCRIPTION": properties.get("MuaStatD"),
            "DESIGNATION_DT": properties.get("MuaDgnDT"),
            "UPDATE_DT": properties.get("MuaUpdDt"),
        }
        return {**feature, "properties": normalized}

    @staticmethod
    def _csv_has_column(path: Path, column: str) -> bool:
        """Return whether a cached CSV has a named column."""

        try:
            with path.open(newline="", encoding="utf-8-sig") as handle:
                return column in (csv.DictReader(handle).fieldnames or ())
        except OSError:
            return False

    @staticmethod
    def _read_csv_rows(path: Path) -> list[dict[str, str]]:
        """Read a UTF-8 CSV while replacing missing values with empty strings."""

        with path.open(newline="", encoding="utf-8-sig") as handle:
            return [
                {key: value or "" for key, value in row.items() if key is not None}
                for row in csv.DictReader(handle)
            ]

    @staticmethod
    def _normalized_county_name(value: str) -> str:
        value = value.casefold().replace("city of ", "")
        value = re.sub(
            r"\b(county|parish|borough|municipality|census area|city)\b", "", value,
        )
        return re.sub(r"[^a-z0-9]+", "", value)

    @staticmethod
    def _normalized_location_name(value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", value.casefold())

    @staticmethod
    def _is_school_based_site(site_name: str) -> bool:
        """Identify HRSA school-based sites that are not general community access."""

        normalized = site_name.casefold()
        return any(marker in normalized for marker in (
            "school", "school-based", "school based", "schoolbase", "sbhc",
        ))

    def _hrsa_healthcare_rows(
        self,
        path: Path,
        *,
        county: str,
        state: str,
    ) -> list[dict[str, str]]:
        """Normalize active HRSA health-center sites for one county."""

        wanted_county = self._normalized_county_name(county)
        rows: list[dict[str, str]] = []
        for row in self._read_csv_rows(path):
            if row.get("Site State Abbreviation", "").strip().upper() != state:
                continue
            if self._normalized_county_name(row.get("Complete County Name", "")) != wanted_county:
                continue
            if row.get("Site Status Description", "").strip().casefold() != "active":
                continue
            site_name = row.get("Site Name", "").strip()
            if self._is_school_based_site(site_name):
                continue
            try:
                longitude = float(row.get("Geocoding Artifact Address Primary X Coordinate", ""))
                latitude = float(row.get("Geocoding Artifact Address Primary Y Coordinate", ""))
            except ValueError:
                continue
            if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
                continue
            location_id = row.get("Health Center Location Identification Number", "").strip()
            health_center_id = (
                row.get("Health Center Number", "").strip()
                or row.get("BPHC Assigned Number", "").strip()
            )
            # HRSA location IDs are coarse codes reused by numerous sites in a
            # health center (and can be values such as "1").  Build a stable
            # location-level key from the identifying site fields instead.
            if not location_id or not health_center_id:
                continue
            address = ", ".join(
                value for value in (
                    row.get("Site Address", "").strip(),
                    row.get("Site City", "").strip(),
                    state,
                    row.get("Site Postal Code", "").strip(),
                ) if value
            )
            source_key = "|".join((
                health_center_id,
                row.get("BPHC Assigned Number", "").strip(),
                location_id,
                site_name.casefold(),
                f"{latitude:.8f}",
                f"{longitude:.8f}",
            ))
            source_id = f"HRSA:{health_center_id}:{hashlib.sha1(source_key.encode('utf-8')).hexdigest()[:16]}"
            rows.append({
                "source_id": source_id, "source": "HRSA",
                "osm_type": "", "osm_id": "",
                "name": site_name,
                "latitude": f"{latitude:.8f}", "longitude": f"{longitude:.8f}",
                "amenity": "clinic", "healthcare": "health_center", "parking": "",
                "address": address,
                "operator": row.get("Health Center Name", "").strip(),
                "healthcare_inventory_version": self.HEALTHCARE_INVENTORY_VERSION,
            })
        return rows

    @staticmethod
    def _locations_within_km(first: Mapping[str, str], second: Mapping[str, str], radius_km: float = 0.15) -> bool:
        """Return whether two normalized healthcare rows are geographically colocated."""

        latitude_a, longitude_a = math.radians(float(first["latitude"])), math.radians(float(first["longitude"]))
        latitude_b, longitude_b = math.radians(float(second["latitude"])), math.radians(float(second["longitude"]))
        value = math.sin((latitude_b - latitude_a) / 2) ** 2
        value += math.cos(latitude_a) * math.cos(latitude_b) * math.sin((longitude_b - longitude_a) / 2) ** 2
        return 2 * 6371.0088 * math.asin(math.sqrt(value)) <= radius_km

    def _merge_healthcare_rows(
        self,
        osm_rows: list[dict[str, str]],
        hrsa_rows: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Merge sources, retaining OSM for an already-mapped colocated facility."""

        merged: list[dict[str, str]] = []
        for row in osm_rows:
            normalized = dict(row)
            normalized["source"] = "OSM"
            normalized["healthcare_inventory_version"] = self.HEALTHCARE_INVENTORY_VERSION
            merged.append(normalized)
        for hrsa_row in hrsa_rows:
            hrsa_name = self._normalized_location_name(hrsa_row["name"])
            duplicate = any(
                hrsa_name
                and hrsa_name == self._normalized_location_name(existing.get("name", ""))
                and self._locations_within_km(hrsa_row, existing)
                for existing in merged
            )
            if not duplicate:
                merged.append(hrsa_row)
        return sorted(merged, key=lambda row: row["source_id"])

    def _download_osm_locations_csv(
        self,
        *,
        county: str,
        state: str,
        filename_suffix: str,
        query_filters: tuple[str, ...],
        overwrite: bool,
    ) -> Path:
        """Download tagged OSM locations inside a county and normalize to CSV."""

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "osm" / f"{safe_name}_{filename_suffix}.csv"
        if self._is_cached(destination, overwrite):
            return destination

        area_filter = self._resolve_osm_boundary_filter(
            county, state, overwrite=overwrite
        )
        clauses = "".join(f"{query_filter}{area_filter};" for query_filter in query_filters)
        payload = self._request_overpass_json(
            f"[out:json][timeout:300];({clauses});out center tags;"
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
            raise DownloadError("Overpass returned an unexpected location payload")

        fieldnames = (
            "source_id", "osm_type", "osm_id", "name", "latitude", "longitude",
            "amenity", "healthcare", "parking", "address", "operator",
        )
        rows: list[dict[str, object]] = []
        seen: set[tuple[str, object]] = set()
        for element in payload["elements"]:
            if not isinstance(element, dict):
                continue
            osm_type, osm_id = element.get("type"), element.get("id")
            if not isinstance(osm_type, str) or osm_id is None:
                continue
            key = (osm_type, osm_id)
            if key in seen:
                continue
            seen.add(key)
            latitude, longitude = self._osm_location_coordinates(element)
            if latitude is None or longitude is None:
                continue
            tags = element.get("tags") if isinstance(element.get("tags"), dict) else {}
            rows.append({
                "source_id": f"OSM:{osm_type}/{osm_id}",
                "osm_type": osm_type,
                "osm_id": osm_id,
                "name": tags.get("name", ""),
                "latitude": latitude,
                "longitude": longitude,
                "amenity": tags.get("amenity", ""),
                "healthcare": tags.get("healthcare", ""),
                "parking": tags.get("parking", ""),
                "address": self._osm_address(tags),
                "operator": tags.get("operator", ""),
            })

        rows.sort(key=lambda row: (str(row["osm_type"]), str(row["osm_id"])))
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            with partial.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return destination

    @staticmethod
    def _osm_location_coordinates(element: dict[str, object]) -> tuple[float | None, float | None]:
        """Return a node's coordinates or the center supplied for an OSM area."""

        coordinates = element.get("center")
        if not isinstance(coordinates, dict):
            coordinates = element
        latitude, longitude = coordinates.get("lat"), coordinates.get("lon")
        if isinstance(latitude, (int, float)) and isinstance(longitude, (int, float)):
            return float(latitude), float(longitude)
        return None, None

    @staticmethod
    def _osm_address(tags: dict[object, object]) -> str:
        """Format the address tags commonly present in OSM location records."""

        parts = [
            str(tags[key]).strip()
            for key in ("addr:housenumber", "addr:street", "addr:city", "addr:state", "addr:postcode")
            if str(tags.get(key, "")).strip()
        ]
        return ", ".join(parts)
