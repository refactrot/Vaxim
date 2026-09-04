"""PopulationHousing: internal implementation used by SyntheticPopulationGenerator."""
from __future__ import annotations
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Mapping, Sequence
from .population_types import PopulationGenerationError, _ResidentialBuilding, _SyntheticAgent


class PopulationHousing:
    def _assign_homes(
        self,
        agents_by_tract: Mapping[str, list[_SyntheticAgent]],
        *,
        county: str,
        state: str,
        tract_geometries: Mapping[str, Mapping[str, object]],
        rng: random.Random,
        tract_housing_units: Mapping[str, int] | None = None,
    ) -> tuple[int, int]:
        """Place simulated households in residential units within their tract.

        A person is never assigned by cycling through a short building list or
        scattered uniformly across a tract. A unit can hold one simulated
        adult household; incomplete public coverage is calibrated across real
        OSM residential building/address locations and labelled as such.
        """
        buildings_by_tract = self._load_residential_buildings(
            county, state, tract_geometries
        )
        all_buildings = [
            building
            for tract_buildings in buildings_by_tract.values()
            for building in tract_buildings
        ]
        if not all_buildings:
            raise PopulationGenerationError(
                "The OSM inventory contains no usable building or address locations"
            )
        total_agents = sum(len(agents) for agents in agents_by_tract.values())
        progress = self._show_progress("      Agents", 0, total_agents, last=-1)
        assigned = 0
        used: set[str] = set()
        households_created = 0
        calibrated_households = 0
        nearest_tract_proxy_households = 0
        for geoid, tract_agents in agents_by_tract.items():
            households = self._form_adult_households(tract_agents, rng)
            households_created += len(households)
            candidates = buildings_by_tract.get(geoid, [])
            if not candidates:
                nearest = self._nearest_buildings_for_tract(
                    geoid, all_buildings, tract_geometries
                )[0]
                candidates = [
                    _ResidentialBuilding(
                        nearest.home_id,
                        nearest.longitude,
                        nearest.latitude,
                        nearest.unit_capacity,
                        "osm_nearest_tract_proxy",
                    )
                ]
                nearest_tract_proxy_households += len(households)
            required_units = max(
                len(households),
                int((tract_housing_units or {}).get(geoid, len(households))),
            )
            units = self._calibrated_residential_units(candidates, required_units, rng)
            rng.shuffle(units)
            for household_number, household in enumerate(households, start=1):
                household_id = f"HH-{geoid}-{household_number:06d}"
                building, unit_number, source = units.pop()
                home_id = f"{building.home_id}-unit-{unit_number}"
                longitude, latitude = building.longitude, building.latitude
                if source == "osm_inventory_calibrated_unit":
                    calibrated_households += 1
                used.add(home_id)
                for person in household:
                    person.household_id = household_id
                    person.home_id = home_id
                    person.home_source = source
                    person.home_latitude = latitude
                    person.home_longitude = longitude
                    assigned += 1
            progress = self._show_progress(
                "      Agents", assigned, total_agents, last=progress
            )
        self._last_home_assignment = {
            "households_created": households_created,
            "osm_inventory_calibrated_households": calibrated_households,
            "nearest_tract_proxy_households": nearest_tract_proxy_households,
            "osm_residential_units_used": households_created,
        }
        return assigned, len(used)

    @staticmethod
    def _calibrated_residential_units(
        buildings: Sequence[_ResidentialBuilding],
        required_households: int,
        rng: random.Random,
    ) -> list[tuple[_ResidentialBuilding, int, str]]:
        """Create finite OSM-backed units, calibrated only when needed.

        Incomplete public OSM coverage must not turn into random points across a
        tract.  When documented building units are fewer than the modelled
        adult households, distribute a finite number of additional units across
        actual OSM building/address locations in proportion to their recorded
        capacity.  The output labels these calibrated assignments explicitly.
        """
        declared = sum(building.unit_capacity for building in buildings)
        if declared < 1:
            raise PopulationGenerationError("Residential inventory contains no usable units")
        extras = max(0, required_households - declared)
        weights = [building.unit_capacity for building in buildings]
        total_weight = sum(weights)
        additions = [math.floor(extras * weight / total_weight) for weight in weights]
        remainder = extras - sum(additions)
        if remainder:
            order = list(range(len(buildings)))
            rng.shuffle(order)
            order.sort(
                key=lambda index: extras * weights[index] / total_weight - additions[index],
                reverse=True,
            )
            for index in order[:remainder]:
                additions[index] += 1
        return [
            (
                building,
                unit_number,
                building.source
                if unit_number <= building.unit_capacity
                else (
                    "osm_inventory_calibrated_unit"
                    if building.source == "osm_residential_unit"
                    else f"{building.source}_calibrated"
                ),
            )
            for building, extra_units in zip(buildings, additions)
            for unit_number in range(1, building.unit_capacity + extra_units + 1)
        ]

    @staticmethod
    def _form_adult_households(
        agents: Sequence[_SyntheticAgent], rng: random.Random
    ) -> list[list[_SyntheticAgent]]:
        """Group adult agents into reproducible simulated households.

        The current public controls model adults only, so these are explicitly
        adult-household groups rather than inferred complete households with
        children.  The size distribution avoids placing every adult alone
        while retaining the original person-level demographic fit.
        """
        shuffled = list(agents)
        rng.shuffle(shuffled)
        households: list[list[_SyntheticAgent]] = []
        offset = 0
        while offset < len(shuffled):
            household_size = rng.choices(
                population=(1, 2, 3, 4), weights=(0.42, 0.35, 0.16, 0.07), k=1
            )[0]
            households.append(shuffled[offset : offset + household_size])
            offset += household_size
        return households

    def _load_residential_buildings(
        self,
        county: str,
        state: str,
        tract_geometries: Mapping[str, Mapping[str, object]],
    ) -> dict[str, list[_ResidentialBuilding]]:
        overture = self._load_overture_housing_locations(
            county, state, tract_geometries
        )
        if overture:
            return overture
        path = self._existing_data_path(
            Path("osm")
            / f"{self._safe_name(f'{county}_{state}')}_residential_buildings.osm.json"
        )
        if not path.is_file():
            raise PopulationGenerationError(
                f"OSM residential buildings are missing: {path}. Run "
                "DatasetDownloader.download_osm_residential_buildings first."
            )
        payload = json.loads(path.read_text(encoding="utf-8"))
        elements = payload.get("elements", []) if isinstance(payload, dict) else []
        if not isinstance(elements, list):
            raise PopulationGenerationError(f"Malformed OSM dataset: {path}")

        nodes: dict[int, tuple[float, float]] = {}
        ways: dict[int, list[int]] = {}
        building_relations: list[Mapping[str, object]] = []
        for element in elements:
            if not isinstance(element, dict):
                continue
            identifier = self._safe_int(element.get("id"), -1)
            if identifier < 0:
                continue
            element_type = element.get("type")
            if element_type == "node":
                longitude = self._safe_float(element.get("lon"), math.nan)
                latitude = self._safe_float(element.get("lat"), math.nan)
                if math.isfinite(longitude) and math.isfinite(latitude):
                    nodes[identifier] = (longitude, latitude)
            elif element_type == "way":
                ways[identifier] = [
                    self._safe_int(node_id, -1)
                    for node_id in element.get("nodes", [])
                    if self._safe_int(node_id, -1) >= 0
                ]
            elif element_type == "relation" and self._is_residential_building(element):
                building_relations.append(element)

        relation_way_ids = {
            self._safe_int(member.get("ref"), -1)
            for relation in building_relations
            for member in relation.get("members", [])
            if isinstance(member, dict) and member.get("type") == "way"
        }
        candidates: list[_ResidentialBuilding] = []
        unclassified_candidates: list[_ResidentialBuilding] = []
        for element in elements:
            if not isinstance(element, dict) or element.get("type") != "node":
                continue
            identifier = self._safe_int(element.get("id"), -1)
            if identifier < 0 or not self._is_residential_address(element):
                continue
            longitude = self._safe_float(element.get("lon"), math.nan)
            latitude = self._safe_float(element.get("lat"), math.nan)
            if math.isfinite(longitude) and math.isfinite(latitude):
                candidates.append(
                    _ResidentialBuilding(
                        f"OSM-address-node-{identifier}", longitude, latitude
                    )
                )
        for element in elements:
            if not isinstance(element, dict) or element.get("type") != "way":
                continue
            identifier = self._safe_int(element.get("id"), -1)
            if (
                identifier < 0
                or identifier in relation_way_ids
                or not self._is_residential_building(element)
            ):
                continue
            point = self._osm_element_center(element, ways, nodes)
            if point is not None:
                building = _ResidentialBuilding(
                    f"OSM-way-{identifier}",
                    point[0],
                    point[1],
                    self._residential_unit_capacity(element, ways, nodes),
                )
                candidates.append(building)
        for relation in building_relations:
            identifier = self._safe_int(relation.get("id"), -1)
            point = self._osm_element_center(relation, ways, nodes)
            if identifier >= 0 and point is not None:
                candidates.append(
                    _ResidentialBuilding(
                        f"OSM-relation-{identifier}",
                        point[0],
                        point[1],
                        self._residential_unit_capacity(relation, ways, nodes),
                    )
                )

        # Some rural or lightly mapped tracts have no OSM feature confidently
        # tagged residential. Keep their real building footprints separate so
        # they are used only as a last, visible proxy for that same tract—not
        # as random synthetic coordinates or as candidates elsewhere.
        for element in elements:
            if not isinstance(element, dict) or element.get("type") != "way":
                continue
            identifier = self._safe_int(element.get("id"), -1)
            if identifier < 0 or self._is_residential_building(element):
                continue
            point = self._osm_element_center(element, ways, nodes)
            if point is not None:
                unclassified_candidates.append(
                    _ResidentialBuilding(
                        f"OSM-way-{identifier}", point[0], point[1], 1,
                        "osm_unclassified_building_proxy",
                    )
                )

        # A county can contain hundreds of thousands of OSM building footprints.
        # Index tract bounding boxes into small lon/lat grid cells so point-in-
        # polygon checks consider only nearby tracts rather than every tract.
        grid_size = 0.01
        tract_grid: dict[tuple[int, int], list[str]] = defaultdict(list)
        for geoid, geometry in tract_geometries.items():
            points = [
                point
                for ring in self._geometry_rings(geometry)
                for point in ring
            ]
            if not points:
                continue
            west = min(point[0] for point in points)
            east = max(point[0] for point in points)
            south = min(point[1] for point in points)
            north = max(point[1] for point in points)
            x_cells = range(
                math.floor(west / grid_size),
                math.floor(east / grid_size) + 1,
            )
            y_cells = range(
                math.floor(south / grid_size),
                math.floor(north / grid_size) + 1,
            )
            for x_cell in x_cells:
                for y_cell in y_cells:
                    tract_grid[(x_cell, y_cell)].append(geoid)

        by_tract: dict[str, list[_ResidentialBuilding]] = defaultdict(list)
        unclassified_by_tract: dict[str, list[_ResidentialBuilding]] = defaultdict(list)
        for building, destination in (
            *((building, by_tract) for building in candidates),
            *((building, unclassified_by_tract) for building in unclassified_candidates),
        ):
            cell = (
                math.floor(building.longitude / grid_size),
                math.floor(building.latitude / grid_size),
            )
            nearby_geometries = {
                geoid: tract_geometries[geoid]
                for geoid in tract_grid.get(cell, [])
            }
            geoid = self._tract_containing_point(
                (building.longitude, building.latitude), nearby_geometries
            )
            if geoid is not None:
                destination[geoid].append(building)
        for geoid, proxies in unclassified_by_tract.items():
            if not by_tract.get(geoid):
                by_tract[geoid].extend(proxies)
        return dict(by_tract)

    def _load_overture_housing_locations(
        self,
        county: str,
        state: str,
        tract_geometries: Mapping[str, Mapping[str, object]],
    ) -> dict[str, list[_ResidentialBuilding]]:
        """Build a Census-calibrated candidate inventory from Overture data."""
        safe_name = self._safe_name(f"{county}_{state}")
        building_path = self._existing_data_path(
            Path("overture") / f"{safe_name}_buildings.geojson"
        )
        address_path = self._existing_data_path(
            Path("overture") / f"{safe_name}_addresses.geojson"
        )
        if not building_path.is_file() or not address_path.is_file():
            return {}
        buildings = json.loads(building_path.read_text(encoding="utf-8")).get("features", [])
        addresses = json.loads(address_path.read_text(encoding="utf-8")).get("features", [])
        if not isinstance(buildings, list) or not isinstance(addresses, list):
            return {}
        cell_size = 0.001
        address_cells: set[tuple[int, int]] = set()
        for feature in addresses:
            point = self._geojson_point(feature.get("geometry") if isinstance(feature, dict) else None)
            if point is not None:
                address_cells.add((math.floor(point[0] / cell_size), math.floor(point[1] / cell_size)))
        residential = {"residential", "house", "apartments", "detached", "dwelling_house", "semi", "semidetached_house", "terrace", "bungalow", "cabin", "static_caravan", "dormitory"}
        non_residential = {"commercial", "industrial", "retail", "school", "university", "church", "warehouse", "office", "garage", "shed", "hospital", "hotel", "stadium", "hangar", "parking", "roof", "storage_tank", "factory", "farm", "barn"}
        tract_grid: dict[tuple[int, int], list[str]] = defaultdict(list)
        tract_cell_size = 0.01
        for geoid, geometry in tract_geometries.items():
            rings = self._geometry_rings(geometry)
            points = [point for ring in rings for point in ring]
            if not points:
                continue
            for x_cell in range(math.floor(min(p[0] for p in points) / tract_cell_size), math.floor(max(p[0] for p in points) / tract_cell_size) + 1):
                for y_cell in range(math.floor(min(p[1] for p in points) / tract_cell_size), math.floor(max(p[1] for p in points) / tract_cell_size) + 1):
                    tract_grid[(x_cell, y_cell)].append(geoid)
        by_tract: dict[str, list[_ResidentialBuilding]] = defaultdict(list)
        for feature in buildings:
            if not isinstance(feature, dict):
                continue
            point = self._geojson_point(feature.get("geometry"))
            properties = feature.get("properties", {})
            if point is None or not isinstance(properties, dict):
                continue
            building_class = str(properties.get("class") or "").casefold()
            subtype = str(properties.get("subtype") or "").casefold()
            cell = (math.floor(point[0] / cell_size), math.floor(point[1] / cell_size))
            has_address = any((cell[0] + dx, cell[1] + dy) in address_cells for dx in (-1, 0, 1) for dy in (-1, 0, 1))
            if building_class in non_residential or subtype in {"commercial", "industrial", "education", "religious", "medical"}:
                continue
            if building_class not in residential and subtype != "residential" and not has_address:
                continue
            nearby = {
                geoid: tract_geometries[geoid]
                for geoid in tract_grid.get(
                    (math.floor(point[0] / tract_cell_size), math.floor(point[1] / tract_cell_size)), []
                )
            }
            geoid = self._tract_containing_point(point, nearby)
            if geoid is None:
                continue
            source = "overture_residential_class" if building_class in residential or subtype == "residential" else "overture_address_supported"
            identifier = str(feature.get("id") or f"{point[0]:.7f}-{point[1]:.7f}")
            by_tract[geoid].append(_ResidentialBuilding(f"OVERTURE-{identifier}", point[0], point[1], 1, source))
        return dict(by_tract)

    @staticmethod
    def _geojson_point(geometry: object) -> tuple[float, float] | None:
        if not isinstance(geometry, dict):
            return None
        coordinates = geometry.get("coordinates")
        kind = geometry.get("type")
        if kind == "Point" and isinstance(coordinates, list) and len(coordinates) >= 2:
            try:
                return float(coordinates[0]), float(coordinates[1])
            except (TypeError, ValueError):
                return None
        if kind not in {"Polygon", "MultiPolygon"} or not isinstance(coordinates, list):
            return None
        ring = coordinates[0] if kind == "Polygon" else (coordinates[0][0] if coordinates and coordinates[0] else None)
        if not isinstance(ring, list) or not ring:
            return None
        try:
            points = [(float(point[0]), float(point[1])) for point in ring]
        except (IndexError, TypeError, ValueError):
            return None
        return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points)

    @staticmethod
    def _is_residential_building(element: Mapping[str, object]) -> bool:
        tags = element.get("tags", {})
        if not isinstance(tags, dict):
            return False
        building_type = str(tags.get("building", "")).casefold()
        if building_type in {
            "house",
            "residential",
            "apartments",
            "detached",
            "semidetached_house",
            "terrace",
            "bungalow",
            "cabin",
            "static_caravan",
            "dormitory",
        }:
            return True
        if building_type != "yes":
            return False
        # Generic ``building=yes`` is frequently how individual homes are
        # mapped. Exclude clearly non-residential tagged features while keeping
        # untagged footprints as candidate housing inventory.
        disqualifying_tags = {
            "amenity", "shop", "office", "industrial", "craft", "tourism",
            "aeroway", "man_made", "power", "railway",
        }
        return not any(str(tags.get(key, "")).strip() for key in disqualifying_tags)

    @staticmethod
    def _is_residential_address(element: Mapping[str, object]) -> bool:
        """Accept a geocoded OSM address unless it is clearly non-residential."""
        tags = element.get("tags", {})
        if not isinstance(tags, dict) or not str(tags.get("addr:housenumber", "")).strip():
            return False
        disqualifying_tags = {
            "amenity", "shop", "office", "industrial", "craft", "tourism",
            "aeroway", "man_made", "power", "railway",
        }
        return not any(str(tags.get(key, "")).strip() for key in disqualifying_tags)

    @classmethod
    def _residential_unit_capacity(
        cls,
        element: Mapping[str, object],
        ways: Mapping[int, Sequence[int]],
        nodes: Mapping[int, tuple[float, float]],
    ) -> int:
        """Estimate dwelling units without treating a building as unlimited.

        OSM does not provide a nationwide housing-unit attribute. Explicit
        flats tags are preferred; otherwise footprint area and levels provide a
        conservative estimate for multi-unit residential buildings.
        """
        tags = element.get("tags", {})
        if not isinstance(tags, dict):
            return 1
        for key in ("building:flats", "addr:flats", "flats"):
            value = cls._safe_int(tags.get(key), 0)
            if value > 0:
                return min(value, 500)
        building_type = str(tags.get("building", "")).casefold()
        if building_type in {"house", "detached", "semidetached_house", "terrace", "bungalow", "cabin"}:
            return 1
        levels = max(1, min(cls._safe_int(tags.get("building:levels"), 1), 100))
        area = cls._osm_element_area_square_meters(element, ways, nodes)
        if area <= 0:
            return 8 if building_type in {"apartments", "dormitory"} else 1
        target_square_meters_per_unit = 85.0 if building_type in {"apartments", "dormitory"} else 120.0
        minimum = 2 if building_type in {"apartments", "dormitory"} else 1
        return min(500, max(minimum, math.ceil(area * levels / target_square_meters_per_unit)))

    @classmethod
    def _osm_element_area_square_meters(
        cls,
        element: Mapping[str, object],
        ways: Mapping[int, Sequence[int]],
        nodes: Mapping[int, tuple[float, float]],
    ) -> float:
        if element.get("type") != "way":
            return 0.0
        node_ids = ways.get(cls._safe_int(element.get("id"), -1), [])
        points = [nodes[node_id] for node_id in node_ids if node_id in nodes]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if len(points) < 3:
            return 0.0
        latitude = sum(point[1] for point in points) / len(points)
        longitude = sum(point[0] for point in points) / len(points)
        meters_per_degree_latitude = 111_132.0
        meters_per_degree_longitude = 111_320.0 * math.cos(math.radians(latitude))
        projected = [
            (
                (point[0] - longitude) * meters_per_degree_longitude,
                (point[1] - latitude) * meters_per_degree_latitude,
            )
            for point in points
        ]
        return abs(sum(
            first[0] * second[1] - second[0] * first[1]
            for first, second in zip(projected, [*projected[1:], projected[0]])
        )) / 2.0

    @classmethod
    def _osm_element_center(
        cls,
        element: Mapping[str, object],
        ways: Mapping[int, Sequence[int]],
        nodes: Mapping[int, tuple[float, float]],
    ) -> tuple[float, float] | None:
        center = element.get("center")
        if isinstance(center, dict):
            longitude = cls._safe_float(center.get("lon"), math.nan)
            latitude = cls._safe_float(center.get("lat"), math.nan)
            if math.isfinite(longitude) and math.isfinite(latitude):
                return longitude, latitude

        node_ids: list[int] = []
        if element.get("type") == "way":
            node_ids.extend(ways.get(cls._safe_int(element.get("id"), -1), []))
        elif element.get("type") == "relation":
            for member in element.get("members", []):
                if isinstance(member, dict) and member.get("type") == "way":
                    node_ids.extend(ways.get(cls._safe_int(member.get("ref"), -1), []))
        points = [nodes[node_id] for node_id in node_ids if node_id in nodes]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()
        if not points:
            return None
        return (
            sum(point[0] for point in points) / len(points),
            sum(point[1] for point in points) / len(points),
        )

    @classmethod
    def _nearest_buildings_for_tract(
        cls,
        geoid: str,
        buildings: Sequence[_ResidentialBuilding],
        tract_geometries: Mapping[str, Mapping[str, object]],
    ) -> list[_ResidentialBuilding]:
        rings = cls._geometry_rings(tract_geometries.get(geoid, {}))
        if not rings or not rings[0]:
            return list(buildings)
        ring = rings[0]
        center = (
            sum(point[0] for point in ring) / len(ring),
            sum(point[1] for point in ring) / len(ring),
        )
        nearest = min(
            buildings,
            key=lambda building: (
                (building.longitude - center[0]) ** 2
                + (building.latitude - center[1]) ** 2
            ),
        )
        return [nearest]
