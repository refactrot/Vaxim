"""OsmDownloads: internal implementation used by DatasetDownloader."""
from __future__ import annotations
import json
import os
import shutil
import subprocess
import csv
from pathlib import Path
from urllib.parse import urlencode
from vaxim.progress import report_progress, report_status
from .download_errors import DownloadError


class OsmDownloads:
    def download_osm_residential_buildings(
        self,
        *,
        county: str | None = None,
        state: str | None = None,
        south: float | None = None,
        west: float | None = None,
        north: float | None = None,
        east: float | None = None,
        area_name: str | None = None,
        overwrite: bool = False,
    ) -> Path:
        """Download residential OSM buildings inside a county's OSM boundary.

        ``county`` and ``state`` are the preferred inputs. The legacy bounding
        box arguments remain supported for callers that already have a box,
        but a box is an approximation and does not follow the county boundary.
        """

        manifest: Path | None = None
        if county is not None or state is not None:
            if not county or not state:
                raise ValueError("county and state must be provided together")
            state = self._normalize_state(state)
            safe_name = self._safe_name(f"{county}_{state}")
            destination = self.web_data_dir / "osm" / f"{safe_name}_residential_buildings.osm.json"
            manifest = destination.with_suffix(destination.suffix + ".metadata.json")
            if self._residential_buildings_cached(destination, manifest, overwrite):
                return destination
            area_filter = self._resolve_osm_boundary_filter(
                county, state, overwrite=overwrite
            )
        else:
            if None in (south, west, north, east, area_name):
                raise ValueError("provide county and state, or a complete legacy bounding box")
            if not (-90 <= south < north <= 90):
                raise ValueError("latitude bounds must satisfy -90 <= south < north <= 90")
            if not (-180 <= west < east <= 180):
                raise ValueError("longitude bounds must satisfy -180 <= west < east <= 180")
            safe_name = self._safe_name(area_name)
            area_filter = f"({south},{west},{north},{east})"

        if not safe_name:
            raise ValueError("area_name must contain at least one letter or number")

        # Request the complete building inventory.  Residential classification
        # happens locally because many real homes are tagged only
        # ``building=yes`` and would be silently omitted by a narrow query.
        query = (
            "[out:json][timeout:180];("
            f'way["building"]{area_filter};'
            f'relation["building"]{area_filter};'
            f'node["addr:housenumber"]{area_filter};'
            ");out body;>;out skel qt;"
        )
        url = f"{self.OVERPASS_URL}?{urlencode({'data': query})}"
        path = self._download(
            url,
            self.web_data_dir / "osm" / f"{safe_name}_residential_buildings.osm.json",
            # A prior narrow-query cache has the same filename. Replace it
            # only after this broader inventory downloads successfully.
            overwrite=True,
        )
        if manifest is not None:
            manifest.write_text(
                json.dumps({"version": self.RESIDENTIAL_BUILDING_INVENTORY_VERSION}),
                encoding="utf-8",
            )
        return path

    def download_overture_housing_locations(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> dict[str, Path]:
        """Download county-bounded Overture building and address geometry.

        Overture streams only the requested bounding box from its public,
        cloud-hosted GeoParquet catalogue. It is a nationwide geometry source,
        not a census of verified residential units; ACS housing controls remain
        the authority for unit totals.
        """
        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        root = self.web_data_dir / "overture"
        paths = {
            "buildings": root / f"{safe_name}_buildings.geojson",
            "addresses": root / f"{safe_name}_addresses.geojson",
        }
        manifest = root / f"{safe_name}_housing.metadata.json"
        if self._overture_housing_cached(paths, manifest, overwrite):
            return paths

        results = self._query_nominatim(
            f"{county}, {state}, United States",
            cache_name=f"{county}_{state}_boundary",
            overwrite=overwrite,
        )
        bounds = self._bounding_box_from_results(results)
        if bounds is None:
            raise DownloadError(
                f"Nominatim returned no usable bounding box for {county}, {state}"
            )
        south, west, north, east = bounds
        bbox = f"{west},{south},{east},{north}"
        for feature_type, destination in (
            ("building", paths["buildings"]),
            ("address", paths["addresses"]),
        ):
            # The Overture CLI writes a single large GeoJSON export without a
            # byte total.  Publish an explicit indeterminate stage instead of
            # leaving the preceding coarse download percentage on screen.
            report_status(f"Downloading Overture {feature_type} inventory")
            self._download_overture_type(
                feature_type=feature_type,
                bbox=bbox,
                destination=destination,
            )
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(
                {
                    "version": self.OVERTURE_HOUSING_INVENTORY_VERSION,
                    "county": county,
                    "state": state,
                    "bbox": [west, south, east, north],
                    "provider": "Overture Maps public API",
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return paths

    def _download_overture_type(
        self, *, feature_type: str, bbox: str, destination: Path
    ) -> None:
        executables = [path for path in (shutil.which("overturemaps"),) if path]
        if os.name == "nt":
            located = subprocess.run(
                ["where", "overturemaps"], text=True, capture_output=True, check=False
            )
            executables.extend(
                line.strip() for line in located.stdout.splitlines() if line.strip()
            )
            python_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python"
            if python_root.is_dir():
                executables.extend(
                    str(path)
                    for path in python_root.glob("Python*/Scripts/overturemaps.exe")
                    if path.is_file()
                )
        executables = list(dict.fromkeys(executables))
        if not executables:
            raise DownloadError(
                "Overture support requires the 'overturemaps' package. Install "
                "the project requirements and retry."
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        errors: list[str] = []
        for executable in executables:
            command = [
                executable, "download", "--bbox", bbox, "--type", feature_type,
                "-f", "geojson", "--output", str(partial),
            ]
            try:
                completed = subprocess.run(
                    command, text=True, capture_output=True,
                    timeout=max(300.0, self.timeout * 5), check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                errors.append(str(exc))
                continue
            if completed.returncode == 0 and partial.is_file() and partial.stat().st_size > 0:
                partial.replace(destination)
                return
            errors.append((completed.stderr or completed.stdout).strip()[-500:])
            partial.unlink(missing_ok=True)
        raise DownloadError(
            f"Overture {feature_type} download failed: " + " | ".join(errors)
        )

    def download_osm_road_edges(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download every OSM ``highway`` edge intersecting a county bounding box.

        The output is a directed CSV suitable for constructing a road graph.
        Two directed rows are emitted for ordinary two-way roads; OSM one-way
        and roundabout tags emit only their legal direction. The bounding box
        intentionally preserves useful ingress and egress links for routing.
        """

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "osm" / f"{safe_name}_road_edges.csv"
        if self._is_cached(destination, overwrite):
            return destination

        results = self._query_nominatim(
            f"{county}, {state}, United States",
            cache_name=f"{county}_{state}_boundary",
            overwrite=overwrite,
        )
        bounds = self._bounding_box_from_results(results)
        if bounds is None:
            raise DownloadError(f"Nominatim returned no usable bounding box for {county}, {state}")
        south, west, north, east = bounds
        payload = self._request_overpass_json(
            "[out:json][timeout:900];"
            f'way["highway"]({south},{west},{north},{east});'
            "out body;>;out skel qt;"
        )
        if not isinstance(payload, dict) or not isinstance(payload.get("elements"), list):
            raise DownloadError("Overpass returned an unexpected road-edge payload")

        nodes: dict[int, tuple[float, float]] = {}
        ways: list[dict[str, object]] = []
        for element in payload["elements"]:
            if not isinstance(element, dict):
                continue
            if element.get("type") == "node":
                try:
                    node_id = int(element["id"])
                    latitude, longitude = float(element["lat"]), float(element["lon"])
                except (KeyError, TypeError, ValueError):
                    continue
                if -90 <= latitude <= 90 and -180 <= longitude <= 180:
                    nodes[node_id] = (latitude, longitude)
            elif element.get("type") == "way" and isinstance(element.get("nodes"), list):
                ways.append(element)

        fields = (
            "edge_id", "osm_way_id", "from_node_id", "to_node_id",
            "from_latitude", "from_longitude", "to_latitude", "to_longitude",
            "length_meters", "highway", "name", "oneway", "maxspeed",
            "lanes", "surface", "access", "motor_vehicle",
        )
        rows: list[dict[str, object]] = []
        for way in ways:
            try:
                way_id = int(way["id"])
                way_nodes = [int(node_id) for node_id in way["nodes"]]
            except (KeyError, TypeError, ValueError):
                continue
            tags = way.get("tags") if isinstance(way.get("tags"), dict) else {}
            if len(way_nodes) < 2 or not str(tags.get("highway", "")).strip():
                continue
            oneway = str(tags.get("oneway", "")).strip().casefold()
            if not oneway and str(tags.get("junction", "")).strip().casefold() == "roundabout":
                oneway = "yes"
            for position, (first_id, second_id) in enumerate(zip(way_nodes, way_nodes[1:])):
                first, second = nodes.get(first_id), nodes.get(second_id)
                if first is None or second is None or not self._edge_intersects_bounds(first, second, bounds):
                    continue
                directions = ((second_id, first_id, second, first, "reverse"),) if oneway == "-1" else ((first_id, second_id, first, second, "forward"),)
                if oneway not in {"yes", "true", "1", "-1"}:
                    directions = (*directions, (second_id, first_id, second, first, "reverse"))
                for from_id, to_id, source, target, direction in directions:
                    rows.append({
                        "edge_id": f"OSM:way/{way_id}:{position}:{direction}",
                        "osm_way_id": way_id,
                        "from_node_id": from_id,
                        "to_node_id": to_id,
                        "from_latitude": f"{source[0]:.8f}",
                        "from_longitude": f"{source[1]:.8f}",
                        "to_latitude": f"{target[0]:.8f}",
                        "to_longitude": f"{target[1]:.8f}",
                        "length_meters": f"{self._haversine_km(source, target) * 1000:.3f}",
                        "highway": tags.get("highway", ""), "name": tags.get("name", ""),
                        "oneway": oneway or "no", "maxspeed": tags.get("maxspeed", ""),
                        "lanes": tags.get("lanes", ""), "surface": tags.get("surface", ""),
                        "access": tags.get("access", ""), "motor_vehicle": tags.get("motor_vehicle", ""),
                    })
        if not rows:
            raise DownloadError(f"Overpass returned no usable highway edges for {county}, {state}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            with partial.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        print(f"Road edges: {len(rows):,} directed OSM highway segments in the {county}, {state} bounding box.")
        return destination

    def download_osm_activity_locations(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download candidate school, workplace, and daily-activity locations from OSM.

        Office, retail, craft, commercial, and industrial features are
        candidate buildings to
        receive synthetic ``work_id`` values after LODES block allocation.
        """

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "osm" / f"{safe_name}_activity_locations.osm.json"
        if self._is_cached(destination, overwrite):
            return destination
        area_filter = self._resolve_osm_boundary_filter(
            county, state, overwrite=overwrite
        )
        # A single all-activity query routinely exceeds Overpass's response
        # timeout for counties such as Cook. Requesting activity classes
        # separately keeps each response bounded and lets us retry a mirror.
        filters = (
            ("schools", ('nwr["amenity"~"^(school|college|university|kindergarten)$"]',)),
            ("restaurants", ('nwr["amenity"~"^(restaurant|cafe|fast_food|food_court)$"]',)),
            ("errand amenities", ('nwr["amenity"~"^(pharmacy|bank|post_office|marketplace|clinic|doctors)$"]',)),
            ("errand retail", ('nwr["shop"~"^(supermarket|convenience|department_store|mall|clothes|shoes|hardware|furniture|electronics|beauty|hairdresser|bakery|butcher|greengrocer|variety_store|general|discount)$"]',)),
            ("recreation", ('nwr["leisure"~"^(park|garden|pitch|sports_centre|fitness_centre|stadium|playground|swimming_pool)$"]',)),
            # Keep sparse rural counties from depending on one combined
            # workplace query: an Overpass timeout for either tag used to
            # discard the otherwise bounded activity download.
            ("office workplaces", ('nwr["office"]',)),
            ("craft workplaces", ('nwr["craft"]',)),
        )
        elements: dict[tuple[str, object], object] = {}
        for index, (label, activity_filters) in enumerate(filters):
            handled = report_progress("Downloading OSM locations", index, len(filters))
            if not handled:
                print(f"Downloading OSM {label}...", flush=True)
            clauses = "".join(f"{activity_filter}{area_filter};" for activity_filter in activity_filters)
            query = f"[out:json][timeout:300];({clauses});out center tags;"
            payload = self._request_overpass_json(query)
            if not isinstance(payload, dict):
                raise DownloadError("Overpass returned an unexpected activity-location payload")
            for element in payload.get("elements", []):
                if isinstance(element, dict) and "type" in element and "id" in element:
                    elements[(str(element["type"]), element["id"])] = element
        report_progress("Downloading OSM locations", len(filters), len(filters))
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            partial.write_text(json.dumps({"elements": list(elements.values())}), encoding="utf-8")
            if partial.stat().st_size == 0:
                raise DownloadError("Overpass returned no activity-location response")
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        return destination

    def download_osm_parking_locations(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download non-garage OSM parking locations in a county to CSV.

        The result includes OSM nodes, ways, and relations tagged
        ``amenity=parking``.  Garage-specific values, multi-storey and
        underground parking, and ``building=parking`` structures are excluded;
        these are not suitable mobile-clinic staging locations.
        """

        return self._download_osm_locations_csv(
            county=county,
            state=state,
            filename_suffix="parking_locations",
            query_filters=(
                'nwr["amenity"="parking"]["parking"!="garage"]["parking"!="garage_boxes"]["parking"!="multi-storey"]["parking"!="underground"]["building"!="parking"]',
            ),
            overwrite=overwrite,
        )

    def download_osm_healthcare_locations(
        self,
        *,
        county: str,
        state: str,
        overwrite: bool = False,
    ) -> Path:
        """Download and merge general-public OSM and HRSA healthcare to one CSV.

        OSM supplies pharmacies, clinics, doctors' offices, hospitals, nurses,
        and community health workers.  HRSA supplies active Health Center
        Program service-delivery and look-alike sites, which fills important
        safety-net gaps when a clinic has not been mapped in OSM. HRSA
        school-based clinics are omitted because their access is restricted to
        enrolled students and they should not suppress community van demand.
        The returned file is the existing ``*_healthcare_locations.csv``
        interface used by both optimizers and visualizations.
        """

        if not county.strip():
            raise ValueError("county must not be empty")
        state = self._normalize_state(state)
        safe_name = self._safe_name(f"{county}_{state}")
        destination = self.web_data_dir / "osm" / f"{safe_name}_healthcare_locations.csv"
        # Refresh older merged files once so school-based sites are removed
        # from the derived county inventory.
        if (
            self._is_cached(destination, overwrite)
            and self._csv_has_column(destination, "source")
            and self._csv_has_column(destination, "healthcare_inventory_version")
        ):
            return destination

        osm_path = self._download_osm_locations_csv(
            county=county,
            state=state,
            filename_suffix="healthcare_locations_osm",
            query_filters=(
                'nwr["amenity"~"^(clinic|doctors|hospital|pharmacy)$"]',
                'nwr["healthcare"~"^(clinic|doctor|hospital|pharmacy|nurse|community_health_worker)$"]',
            ),
            overwrite=overwrite,
        )
        hrsa_path = self._download(
            self.HRSA_HEALTH_CENTER_SITES_URL,
            self.web_data_dir / "hrsa" / "health_center_service_delivery_and_lookalike_sites.csv",
            overwrite=overwrite,
        )
        osm_rows = self._read_csv_rows(osm_path)
        hrsa_rows = self._hrsa_healthcare_rows(hrsa_path, county=county, state=state)
        merged = self._merge_healthcare_rows(osm_rows, hrsa_rows)
        fieldnames = (
            "source_id", "source", "osm_type", "osm_id", "name", "latitude", "longitude",
            "amenity", "healthcare", "parking", "address", "operator", "healthcare_inventory_version",
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_name(f"{destination.name}.part")
        try:
            with partial.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(merged)
            partial.replace(destination)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        print(
            f"Healthcare locations: {len(osm_rows):,} from OSM + "
            f"{len(hrsa_rows):,} from HRSA = {len(merged):,} after deduplication."
        )
        return destination
