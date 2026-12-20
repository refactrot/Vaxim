"""PopulationGeography: internal implementation used by SyntheticPopulationGenerator."""
from __future__ import annotations
import json
import os
import re
import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from vaxim.network import full_jitter_delay
from .data_downloader import DatasetDownloader
from .population_types import PopulationGenerationError


class PopulationGeography:
    def _load_county_boundary(
        self, county: str, state: str
    ) -> Mapping[str, object]:
        """Load the administrative polygon for one US county."""
        relative = Path("osm") / f"{self._safe_name(f'{county}_{state}')}_boundary.json"
        cache_path = self._existing_data_path(relative)
        payload: object | None = None
        if cache_path.is_file():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if not self._boundary_result(payload):
            query = urlencode(
                {
                    "q": f"{county}, {state}, United States",
                    "format": "jsonv2",
                    "limit": 5,
                    "countrycodes": "us",
                    "addressdetails": 1,
                    "polygon_geojson": 1,
                    "dedupe": 0,
                }
            )
            payload = self._request_json(f"{self.NOMINATIM_URL}?{query}")
            cache_path = self._data_candidates(relative)[0]
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        result = self._boundary_result(payload)
        if result is None:
            raise PopulationGenerationError(
                f"Nominatim returned no administrative polygon for {county}, {state}"
            )
        return result["geojson"]

    @staticmethod
    def _boundary_result(payload: object) -> Mapping[str, object] | None:
        if not isinstance(payload, list):
            return None
        for result in payload:
            if not isinstance(result, dict):
                continue
            geometry = result.get("geojson")
            if isinstance(geometry, dict) and geometry.get("type") in {
                "Polygon",
                "MultiPolygon",
            }:
                return result
        return None

    @staticmethod
    def _point_boundary_result(
        payload: object, city: str
    ) -> Mapping[str, object] | None:
        """Turn an exact Nominatim point result into its supplied local extent.

        Small US places (hamlets, unincorporated communities, and some CDPs)
        are often mapped as a point rather than an administrative polygon.
        Nominatim supplies a bounding box for those results, which is the
        narrowest reliable local boundary available without expanding the
        synthetic population to the whole county.
        """
        if not isinstance(payload, list):
            return None
        wanted_name = city.strip().casefold()
        for candidate in payload:
            if not isinstance(candidate, dict):
                continue
            name = candidate.get("name")
            geometry = candidate.get("geojson")
            bounding_box = candidate.get("boundingbox")
            if (
                not isinstance(name, str)
                or name.strip().casefold() != wanted_name
                or not isinstance(geometry, dict)
                or geometry.get("type") != "Point"
                or not isinstance(bounding_box, list)
                or len(bounding_box) != 4
            ):
                continue
            try:
                south, north, west, east = (
                    float(value) for value in bounding_box
                )
            except (TypeError, ValueError):
                continue
            if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
                continue
            result = dict(candidate)
            result["geojson"] = {
                "type": "Polygon",
                "coordinates": [
                    [
                        [west, south],
                        [east, south],
                        [east, north],
                        [west, north],
                        [west, south],
                    ]
                ],
            }
            return result
        return None

    def _load_tract_geometries(
        self, county: str, state: str
    ) -> dict[str, Mapping[str, object]]:
        relative = (
            Path("geography")
            / str(self.year)
            / f"{self._safe_name(f'{county}_{state}')}_tracts.geojson"
        )
        path = self._existing_data_path(relative)
        if not path.is_file():
            raise PopulationGenerationError(
                f"Census tract geometry is missing: {path}. Run "
                "DatasetDownloader.download_census_tract_geometries first."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        features = payload.get("features", []) if isinstance(payload, dict) else []
        geometries: dict[str, Mapping[str, object]] = {}
        for feature in features:
            if not isinstance(feature, dict):
                continue
            properties = feature.get("properties", {})
            geometry = feature.get("geometry")
            if not isinstance(properties, dict) or not isinstance(geometry, dict):
                continue
            geoid = str(
                properties.get("GEOID")
                or properties.get("GEOID20")
                or properties.get("geoid")
                or ""
            )
            if len(geoid) == 11:
                geometries[geoid] = geometry
        if not geometries:
            raise PopulationGenerationError(f"No tract geometries were found in {path}")
        return geometries

    @staticmethod
    def _geometry_rings(geometry: Mapping[str, object]) -> list[list[tuple[float, float]]]:
        geometry_type = geometry.get("type")
        coordinates = geometry.get("coordinates")
        if not isinstance(coordinates, list):
            return []
        polygons = coordinates if geometry_type == "MultiPolygon" else [coordinates]
        if geometry_type not in {"Polygon", "MultiPolygon"}:
            return []
        rings: list[list[tuple[float, float]]] = []
        for polygon in polygons:
            if not isinstance(polygon, list) or not polygon:
                continue
            exterior = polygon[0]
            if not isinstance(exterior, list):
                continue
            try:
                ring = [(float(point[0]), float(point[1])) for point in exterior]
            except (IndexError, TypeError, ValueError):
                continue
            if len(ring) >= 3:
                rings.append(ring)
        return rings

    @classmethod
    def _geometries_intersect(
        cls, left: Mapping[str, object], right: Mapping[str, object]
    ) -> bool:
        return any(
            cls._rings_intersect(left_ring, right_ring)
            for left_ring in cls._geometry_rings(left)
            for right_ring in cls._geometry_rings(right)
        )

    @classmethod
    def _geometries_overlap(
        cls, left: Mapping[str, object], right: Mapping[str, object]
    ) -> bool:
        """Return whether polygon interiors overlap with positive area.

        Boundary-only contact is excluded so a county does not acquire tracts
        from an adjacent county merely because their borders touch.
        """

        return any(
            cls._rings_overlap(left_ring, right_ring)
            for left_ring in cls._geometry_rings(left)
            for right_ring in cls._geometry_rings(right)
        )

    @classmethod
    def _rings_overlap(
        cls,
        left: Sequence[tuple[float, float]],
        right: Sequence[tuple[float, float]],
    ) -> bool:
        if any(cls._point_strictly_in_ring(point, right) for point in left):
            return True
        if any(cls._point_strictly_in_ring(point, left) for point in right):
            return True
        left_center = cls._ring_mean(left)
        right_center = cls._ring_mean(right)
        between_centers = (
            (left_center[0] + right_center[0]) / 2.0,
            (left_center[1] + right_center[1]) / 2.0,
        )
        if cls._point_strictly_in_ring(
            between_centers, left
        ) and cls._point_strictly_in_ring(between_centers, right):
            return True
        left_edges = list(zip(left, [*left[1:], left[0]]))
        right_edges = list(zip(right, [*right[1:], right[0]]))
        return any(
            cls._segments_cross(a1, a2, b1, b2)
            for a1, a2 in left_edges
            for b1, b2 in right_edges
        )

    @staticmethod
    def _ring_mean(
        ring: Sequence[tuple[float, float]],
    ) -> tuple[float, float]:
        points = list(ring)
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        return (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )

    @classmethod
    def _rings_intersect(
        cls,
        left: Sequence[tuple[float, float]],
        right: Sequence[tuple[float, float]],
    ) -> bool:
        def bounds(ring: Sequence[tuple[float, float]]) -> tuple[float, float, float, float]:
            xs = [point[0] for point in ring]
            ys = [point[1] for point in ring]
            return min(xs), min(ys), max(xs), max(ys)

        a = bounds(left)
        b = bounds(right)
        if a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]:
            return False
        if cls._point_in_ring(left[0], right) or cls._point_in_ring(right[0], left):
            return True
        left_edges = list(zip(left, [*left[1:], left[0]]))
        right_edges = list(zip(right, [*right[1:], right[0]]))
        return any(
            cls._segments_intersect(a1, a2, b1, b2)
            for a1, a2 in left_edges
            for b1, b2 in right_edges
        )

    @staticmethod
    def _point_in_ring(
        point: tuple[float, float], ring: Sequence[tuple[float, float]]
    ) -> bool:
        x, y = point
        inside = False
        previous = ring[-1]
        for current in ring:
            x1, y1 = previous
            x2, y2 = current
            cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
            if abs(cross) < 1e-12 and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
                return True
            if (y1 > y) != (y2 > y):
                intersection_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
                if x <= intersection_x:
                    inside = not inside
            previous = current
        return inside

    @classmethod
    def _point_strictly_in_ring(
        cls,
        point: tuple[float, float],
        ring: Sequence[tuple[float, float]],
    ) -> bool:
        if cls._point_on_ring(point, ring):
            return False
        return cls._point_in_ring(point, ring)

    @staticmethod
    def _point_on_ring(
        point: tuple[float, float],
        ring: Sequence[tuple[float, float]],
    ) -> bool:
        x, y = point
        for start, end in zip(ring, [*ring[1:], ring[0]]):
            cross = (x - start[0]) * (end[1] - start[1]) - (
                y - start[1]
            ) * (end[0] - start[0])
            if (
                abs(cross) < 1e-12
                and min(start[0], end[0]) <= x <= max(start[0], end[0])
                and min(start[1], end[1]) <= y <= max(start[1], end[1])
            ):
                return True
        return False

    @staticmethod
    def _segments_cross(
        a1: tuple[float, float],
        a2: tuple[float, float],
        b1: tuple[float, float],
        b2: tuple[float, float],
    ) -> bool:
        def orientation(
            p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]
        ) -> float:
            return (q[0] - p[0]) * (r[1] - p[1]) - (
                q[1] - p[1]
            ) * (r[0] - p[0])

        values = (
            orientation(a1, a2, b1),
            orientation(a1, a2, b2),
            orientation(b1, b2, a1),
            orientation(b1, b2, a2),
        )
        return values[0] * values[1] < 0 and values[2] * values[3] < 0

    @staticmethod
    def _segments_intersect(
        a1: tuple[float, float],
        a2: tuple[float, float],
        b1: tuple[float, float],
        b2: tuple[float, float],
    ) -> bool:
        def orientation(
            p: tuple[float, float], q: tuple[float, float], r: tuple[float, float]
        ) -> float:
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

        values = (
            orientation(a1, a2, b1),
            orientation(a1, a2, b2),
            orientation(b1, b2, a1),
            orientation(b1, b2, a2),
        )
        if values[0] * values[1] < 0 and values[2] * values[3] < 0:
            return True
        for value, point, start, end in (
            (values[0], b1, a1, a2),
            (values[1], b2, a1, a2),
            (values[2], a1, b1, b2),
            (values[3], a2, b1, b2),
        ):
            if abs(value) < 1e-12 and min(start[0], end[0]) <= point[0] <= max(start[0], end[0]) and min(start[1], end[1]) <= point[1] <= max(start[1], end[1]):
                return True
        return False

    @staticmethod
    def _match_county(
        county_hint: str, age_rows: Iterable[Mapping[str, object]]
    ) -> tuple[str, str]:
        counties: dict[str, str] = {}
        for row in age_rows:
            name = str(row.get("NAME", ""))
            parts = [part.strip() for part in name.split(",")]
            if len(parts) >= 3 and row.get("county"):
                counties[parts[-2]] = str(row["county"])

        def key(value: str) -> str:
            value = value.casefold().strip()
            if value.startswith("city of "):
                value = f"{value[8:]} city"
            return re.sub(r"[^a-z0-9]+", "", value)

        exact = [(name, fips) for name, fips in counties.items() if key(name) == key(county_hint)]
        if len(exact) == 1:
            return exact[0]

        def core(value: str) -> str:
            value = value.casefold().replace("city of ", "")
            return re.sub(
                r"[^a-z0-9]+",
                "",
                re.sub(
                    r"\b(county|parish|borough|municipality|census area|city)\b",
                    "",
                    value,
                ),
            )

        fallback = [
            (name, fips) for name, fips in counties.items() if core(name) == core(county_hint)
        ]
        if len(fallback) == 1:
            return fallback[0]
        raise PopulationGenerationError(
            f"County {county_hint!r} could not be matched unambiguously to the ACS files"
        )

    @staticmethod
    def _county_fips_from_tracts(tract_geoids: Iterable[str]) -> str:
        county_fips = {
            str(geoid)[2:5]
            for geoid in tract_geoids
            if len(str(geoid)) >= 5
        }
        if len(county_fips) != 1:
            raise PopulationGenerationError(
                "The city boundary spans multiple county-equivalents and its "
                "Nominatim result does not identify one"
            )
        return next(iter(county_fips))

    @staticmethod
    def _county_name_for_fips(
        county_fips: str, age_rows: Iterable[Mapping[str, object]]
    ) -> str:
        names = {
            str(row.get("NAME", "")).split(",")[-2].strip()
            for row in age_rows
            if str(row.get("county", "")).zfill(3) == county_fips
            and len(str(row.get("NAME", "")).split(",")) >= 3
        }
        if len(names) != 1:
            raise PopulationGenerationError(
                f"County FIPS {county_fips!r} could not be matched to the ACS files"
            )
        return next(iter(names))

    @staticmethod
    def _independent_city_county(
        city: str, age_rows: Iterable[Mapping[str, object]]
    ) -> tuple[str, str] | None:
        def normalized(value: str) -> str:
            return re.sub(r"[^a-z0-9]+", "", value.casefold())

        city_key = normalized(city)
        candidates: dict[str, str] = {}
        for row in age_rows:
            parts = [part.strip() for part in str(row.get("NAME", "")).split(",")]
            if len(parts) < 3 or not row.get("county"):
                continue
            county_name = parts[-2]
            city_name = re.sub(r"\bcity$", "", county_name, flags=re.IGNORECASE).strip()
            if (
                county_name.casefold().endswith(" city")
                and normalized(city_name) == city_key
            ):
                candidates[str(row["county"]).zfill(3)] = county_name
        if len(candidates) == 1:
            county_fips, county_name = next(iter(candidates.items()))
            return county_name, county_fips
        return None

    def _fetch_city_adult_population(self, city: str, state: str) -> int:
        state_fips = DatasetDownloader.STATE_FIPS[state]
        census_api_key = os.getenv("CENSUS_API_KEY")
        if not census_api_key:
            raise PopulationGenerationError(
                "CENSUS_API_KEY must be set when population is omitted"
            )
        child_variables = [
            *(f"B01001_{number:03d}E" for number in range(3, 7)),
            *(f"B01001_{number:03d}E" for number in range(27, 31)),
        ]
        variables = ["NAME", "B01001_001E", *child_variables]
        query = urlencode(
            {
                "get": ",".join(variables),
                "for": "place:*",
                "in": f"state:{state_fips}",
                "key": census_api_key,
            }
        )
        payload = self._request_json(
            f"{self.CENSUS_API_URL.format(year=self.year)}?{query}"
        )
        if not isinstance(payload, list) or len(payload) < 2:
            raise PopulationGenerationError("Unexpected Census ACS place response")
        rows = [dict(zip(payload[0], values)) for values in payload[1:]]

        def place_key(value: str) -> str:
            label = value.split(",", 1)[0].casefold().strip()
            label = re.sub(
                r"\s+(city|town|village|borough|cdp|municipality|balance)$", "", label
            )
            return re.sub(r"[^a-z0-9]+", "", label)

        matches = [row for row in rows if place_key(str(row.get("NAME", ""))) == place_key(city)]
        if len(matches) != 1:
            names = [str(row.get("NAME", "")) for row in matches]
            raise PopulationGenerationError(
                f"Could not uniquely match {city}, {state} in the Census place API: {names}"
            )
        row = matches[0]
        total = self._as_int(row["B01001_001E"])
        children = sum(self._as_int(row[variable]) for variable in child_variables)
        adults = total - children
        if adults < 1:
            raise PopulationGenerationError(
                f"Census returned no adult population for {city}, {state}"
            )
        return adults

    def _request_json(self, url: str) -> object:
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                request = Request(url, headers={"User-Agent": self.user_agent})
                with urlopen(request, timeout=self.timeout) as response:
                    return json.load(response)
            except (HTTPError, URLError, OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(full_jitter_delay(attempt))
        raise PopulationGenerationError(
            f"Failed to retrieve required geographic data after {self.retries} attempts: "
            f"{last_error}"
        ) from last_error
