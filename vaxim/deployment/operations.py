"""User-authorized operations used by internal master-terminal specialists."""

from __future__ import annotations

import json
import csv
import webbrowser
from dataclasses import asdict
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from vaxim.abm.vaccination import VaccinationOutlet, load_vaccination_behavior, train_vaccination_behavior
from vaxim.abm.integrated_vaccination import run_integrated_uptake
from vaxim.deployment.dual_optimizer import optimize_split_fleet_triangle
from vaxim.deployment.demand_estimation import label_frontier_sites_with_nearest_pois
from vaxim.visualization.placement_maps import generate_epsilon_triangle_map
from vaxim.visualization.route_maps import generate_vaccination_route_map
from vaxim.mobility.weekly_trip_assignment import assign_weekly_trip_chains
from vaxim.mobility import resolve_cbsa
from vaxim.preprocessing.data_downloader import DatasetDownloader
from vaxim.preprocessing.population_generator import SyntheticPopulationGenerator
from vaxim.routing import Depot, RoutingOptions, VaccinationStop, plan_routes
from vaxim.routing_cli import _load_depots, _load_stops, _road_travel_minutes, _select_depots
from vaxim.routing import load_road_graph
from vaxim.visualization.population_map import render_population_map

from .candidates import import_frontier_csv
from .demo_cache import record_triangle_cache_key, simulation_cache_key
from .jobs import ManagedJobRunner
from .scenario import Artifact, BehaviorModelArtifact, RouteArtifact, Scenario, SimulationArtifact


class TriangleRequest(BaseModel):
    county: str
    state: str
    trip_legs_csv: str
    poi_csv: str
    population_csv: str
    output_dir: str
    k_min: int = Field(default=1, ge=1)
    k_max: int = Field(default=6, ge=1)
    routine_coverage_target: float = Field(default=.95, ge=0, le=1)
    mua_coverage_target: float = Field(default=.95, ge=0, le=1)
    data_dir: str = "data"
    time_limit_seconds: int = Field(default=30, ge=1)
    recommended_profile_id: str | None = None
    depot_policy: str = "all_eligible"


def _scenario_triangle_output_dir(scenario: Scenario, request: TriangleRequest) -> Path:
    """Keep each scenario's frontier immutable to later county runs.

    The request's output directory is the shared deployment root used by the
    command and natural-language entry points.  Putting the frontier beneath
    the scenario ID prevents a later optimization from replacing the HTML,
    CSV, or per-profile demand files recorded by an earlier scenario.
    """

    root = Path(request.output_dir)
    return root if root.name == scenario.scenario_id else root / scenario.scenario_id


class PopulationRequest(BaseModel):
    city: str | None = None
    state: str | None = None
    data_dir: str = "data"
    population_size: int | None = Field(default=None, ge=100)


class MobilityRequest(BaseModel):
    population_csv: str
    poi_csv: str
    nhts_persons_csv: str
    nhts_trips_csv: str
    cbsa: str
    output_dir: str
    seed: int = 20260823
    population_limit: int | None = Field(default=None, ge=1)


class RouteRequest(BaseModel):
    start_date: str
    horizon_days: int = Field(ge=1)
    van_count: int = Field(ge=1)
    depots: list[dict]
    stops: list[dict]
    van_dose_capacity: int = Field(ge=1)
    daily_route_minutes: int = Field(default=480, ge=1)
    output_path: str


class UptakeRequest(BaseModel):
    population_csv: str
    behavior_model_path: str
    outlets: list[dict]
    output_dir: str
    days: int | None = Field(default=None, ge=1)
    seeds: list[int] = Field(default_factory=lambda: list(range(10)))


class MasterOperations:
    """Queue only explicitly requested work; these methods never choose policy."""

    def __init__(self, jobs: ManagedJobRunner, *, open_visualizations: bool = True) -> None:
        self.jobs = jobs
        self.open_visualizations = open_visualizations

    def _open_visualization(self, path: Path) -> None:
        if self.open_visualizations:
            webbrowser.open(path.resolve().as_uri())

    def queue_data_preparation(self, scenario: Scenario, *, county: str, state: str, data_dir: str = "data"):
        """Build a requested synthetic population from downloader to map."""

        def work(progress) -> tuple[list[str], str]:
            root = Path(data_dir)
            progress("Downloading raw population-generation inputs into data/web")
            # Synthetic homes now use the nationwide Overture building/address
            # inventory. Do not make a population build depend on an unrelated
            # Overpass residential-footprint request, which is both redundant
            # and prone to public-service timeouts.
            paths = DatasetDownloader(data_dir=root).download_all(
                county=county,
                state=state,
                include_osm=False,
                include_osm_activity=False,
                include_overture=True,
            )
            progress("Generating the synthetic population")
            population = SyntheticPopulationGenerator(data_dir=root).generate(county, state)
            progress("Rendering the interactive population map")
            population_map = render_population_map(population)
            progress("Opening the interactive population map")
            self._open_visualization(population_map)
            artifact = scenario.add_artifact(Artifact(
                kind="synthetic_population", producer="DataAgent",
                paths={"data_web": str((root / "web").resolve()), "csv": str(population.resolve()), "map": str(population_map.resolve())},
                summary={"county": county, "state": state, "downloads": sorted(paths)},
            ))
            return [artifact.id], f"Generated the synthetic population and opened its map for {county}, {state}."

        return self.jobs.submit(scenario, "build_synthetic_population", work)

    def queue_population(self, scenario: Scenario, request: PopulationRequest):
        city, state = request.city or scenario.request.city, request.state or scenario.request.state
        if not city or not state:
            raise ValueError("Population generation requires city and state in the request or active scenario")

        def work(progress) -> tuple[list[str], str]:
            root = Path(request.data_dir)
            if not self.open_visualizations:
                progress("Downloading population data")
            DatasetDownloader(data_dir=root).download_all(
                county=city, state=state, include_osm=False,
                include_osm_activity=False, include_overture=True,
            )
            if not self.open_visualizations:
                progress("Generating synthetic population")
            population = SyntheticPopulationGenerator(data_dir=root).generate(city, state, population=request.population_size)
            artifact_paths = {"csv": str(population.resolve())}
            if not self.open_visualizations:
                progress("Rendering population map")
                population_map = render_population_map(population)
                artifact_paths["map"] = str(population_map.resolve())
            artifact = scenario.add_artifact(Artifact(kind="synthetic_population", producer="DataAgent", paths=artifact_paths, summary={"city": city, "state": state, "population_size": request.population_size or "default"}))
            return [artifact.id], f"Generated synthetic population for {city}, {state}."

        return self.jobs.submit(scenario, "generate_population", work)

    def queue_mobility(self, scenario: Scenario, request: MobilityRequest):
        def work() -> tuple[list[str], str]:
            paths = assign_weekly_trip_chains(
                request.population_csv, request.poi_csv, request.nhts_persons_csv, request.nhts_trips_csv,
                cbsa=request.cbsa, output_dir=request.output_dir, seed=request.seed, population_limit=request.population_limit,
            )
            artifact_paths = {name: str(path.resolve()) for name, path in paths.items()}
            # Preserve this source path so later natural-language optimization
            # can use the inputs Vaxim already prepared.
            artifact_paths["poi_csv"] = str(Path(request.poi_csv).resolve())
            artifact = scenario.add_artifact(Artifact(kind="weekly_mobility", producer="DataAgent", paths=artifact_paths, seed=request.seed))
            return [artifact.id], "Generated weekly mobility artifacts."

        return self.jobs.submit(scenario, "generate_mobility", work)

    def queue_triangle(self, scenario: Scenario, request: TriangleRequest):
        if request.k_max < request.k_min:
            raise ValueError("k_max must be at least k_min")

        def work() -> tuple[list[str], str]:
            output_dir = _scenario_triangle_output_dir(scenario, request)
            frontier = optimize_split_fleet_triangle(
                county=request.county, state=request.state, trip_legs_csv=request.trip_legs_csv,
                poi_csv=request.poi_csv, population_csv=request.population_csv, output_dir=output_dir,
                output_csv=output_dir / "split_triangle.csv", k_min=request.k_min, k_max=request.k_max,
                routine_coverage_target=request.routine_coverage_target, mua_coverage_target=request.mua_coverage_target,
                data_dir=request.data_dir, time_limit_seconds=request.time_limit_seconds,
            )
            label_frontier_sites_with_nearest_pois(frontier, request.poi_csv)
            county_key = DatasetDownloader._safe_name(f"{request.county}_{request.state}")
            healthcare = Path(request.data_dir) / "web" / "osm" / f"{county_key}_healthcare_locations.csv"
            mua = Path(request.data_dir) / "web" / "hrsa" / f"{county_key}_mua.geojson"
            boundary = Path(request.data_dir) / "web" / "osm" / f"{county_key}_boundary.json"
            map_path = output_dir / "split_triangle_triangle_map.html"
            if healthcare.is_file():
                generate_epsilon_triangle_map(frontier, healthcare, mua_geojson=mua if mua.is_file() else None,
                                             county_boundary_json=boundary if boundary.is_file() else None, output_path=map_path)
            if map_path.is_file():
                # The triangle is the optimizer's decision surface. Open it
                # when the run finishes instead of returning to a text-only
                # candidate-selection loop.
                self._open_visualization(map_path)
            candidates = import_frontier_csv(scenario, frontier, source="triangle", map_path=map_path if map_path.is_file() else None)
            record_triangle_cache_key(scenario, candidates, request)
            for candidate in candidates:
                demand = output_dir / candidate.id / "site_demand_estimates.csv"
                if demand.is_file():
                    artifact = scenario.add_artifact(Artifact(kind="site_demand", producer="OptimizationAgent", paths={"csv": str(demand.resolve())}, input_artifact_ids=[candidate.artifact_id] if candidate.artifact_id else []))
                    candidate.demand_artifact_id = artifact.id
            artifact_ids = sorted({candidate.artifact_id for candidate in candidates if candidate.artifact_id})
            return artifact_ids, f"Optimized {len(candidates)} triangle profiles and opened the plan triangle map."

        return self.jobs.submit(scenario, "triangle_frontier", work)

    def queue_mobility_and_triangle(self, scenario: Scenario, request: TriangleRequest, *, population_limit: int = 10_000):
        """Create the representative weekly sample, then optimize it in one user-authorized job."""

        def work(progress) -> tuple[list[str], str]:
            root = Path(request.data_dir)
            progress(f"Preparing weekly mobility inputs for a representative {population_limit:,}-agent sample")
            inputs = DatasetDownloader(data_dir=root).download_weekly_mobility_inputs(county=request.county, state=request.state)
            cbsa = resolve_cbsa(request.county, request.state, cache_dir=root)
            output_dir = _scenario_triangle_output_dir(scenario, request)
            weekly_dir = output_dir / "weekly_mobility_10000"
            progress("Generating seven-day trip chains")
            paths = assign_weekly_trip_chains(
                request.population_csv, inputs["mobility_pois"], inputs["nhts_persons"], inputs["nhts_trips"],
                cbsa=cbsa, output_dir=weekly_dir, population_limit=population_limit,
            )
            mobility = scenario.add_artifact(Artifact(
                kind="weekly_mobility", producer="DataAgent",
                paths={**{name: str(path.resolve()) for name, path in paths.items()}, "poi_csv": str(inputs["mobility_pois"].resolve())},
                summary={"county": request.county, "state": request.state, "cbsa": cbsa, "population_limit": population_limit},
            ))
            progress("Running the ten-profile placement triangle")
            frontier = optimize_split_fleet_triangle(
                county=request.county, state=request.state, trip_legs_csv=paths["legs"], poi_csv=inputs["mobility_pois"],
                population_csv=request.population_csv, output_dir=output_dir,
                output_csv=output_dir / "split_triangle.csv", k_min=request.k_min, k_max=request.k_max,
                routine_coverage_target=request.routine_coverage_target, mua_coverage_target=request.mua_coverage_target,
                data_dir=request.data_dir, time_limit_seconds=request.time_limit_seconds,
            )
            label_frontier_sites_with_nearest_pois(frontier, inputs["mobility_pois"])
            county_key = DatasetDownloader._safe_name(f"{request.county}_{request.state}")
            healthcare = root / "web" / "osm" / f"{county_key}_healthcare_locations.csv"
            mua = root / "web" / "hrsa" / f"{county_key}_mua.geojson"
            boundary = root / "web" / "osm" / f"{county_key}_boundary.json"
            map_path = output_dir / "split_triangle_triangle_map.html"
            if healthcare.is_file():
                generate_epsilon_triangle_map(frontier, healthcare, mua_geojson=mua if mua.is_file() else None,
                                             county_boundary_json=boundary if boundary.is_file() else None, output_path=map_path)
            if map_path.is_file():
                self._open_visualization(map_path)
            candidates = import_frontier_csv(scenario, frontier, source="triangle", map_path=map_path if map_path.is_file() else None)
            record_triangle_cache_key(scenario, candidates, request)
            for candidate in candidates:
                demand = output_dir / candidate.id / "site_demand_estimates.csv"
                if demand.is_file():
                    artifact = scenario.add_artifact(Artifact(kind="site_demand", producer="OptimizationAgent", paths={"csv": str(demand.resolve())}, input_artifact_ids=[candidate.artifact_id] if candidate.artifact_id else []))
                    candidate.demand_artifact_id = artifact.id
            return [mobility.id, *sorted({candidate.artifact_id for candidate in candidates if candidate.artifact_id})], (
                f"Generated weekly trip chains for a representative {population_limit:,}-agent sample, optimized "
                f"{len(candidates)} triangle profiles, and opened the plan triangle map. Recommended profile: "
                f"{request.recommended_profile_id or 'none'}."
            )

        return self.jobs.submit(scenario, "mobility_and_triangle_frontier", work)

    def queue_default_route(self, scenario: Scenario, *, van_count: int | None = None):
        """Route the user-selected triangle profile with Vaxim's default operations settings."""

        if scenario.selected_candidate_id is None:
            raise ValueError("A triangle profile must be selected before routing.")
        selected = scenario.candidates[scenario.selected_candidate_id]
        if selected.demand_artifact_id is not None and selected.demand_artifact_id in scenario.artifacts:
            demand_csv = Path(scenario.artifacts[selected.demand_artifact_id].paths["csv"])
        else:
            frontier = scenario.artifacts.get(selected.artifact_id or "")
            frontier_csv = Path(frontier.paths.get("csv", "")) if frontier else Path()
            demand_csv = frontier_csv.parent / selected.id / "site_demand_estimates.csv"
            if not demand_csv.is_file():
                raise ValueError(f"No modeled site demand is available for {selected.id}; rerun the triangle frontier.")
            demand_artifact = scenario.add_artifact(Artifact(
                kind="site_demand", producer="OptimizationAgent", paths={"csv": str(demand_csv.resolve())},
                input_artifact_ids=[selected.artifact_id] if selected.artifact_id else [],
            ))
            selected.demand_artifact_id = demand_artifact.id
        county, state = scenario.request.city, scenario.request.state
        if not county or not state:
            raise ValueError("Routing requires an active county and state.")
        fleet = van_count if van_count is not None else int(selected.metrics.get("fleet_cap") or 0)
        if fleet < 1:
            if van_count is not None:
                raise ValueError("Routing van count must be at least one.")
            fleet = max(1, len(selected.site_ids))

        def work(progress) -> tuple[list[str], str]:
            root = Path("data")
            key = DatasetDownloader._safe_name(f"{county}_{state}")
            healthcare = root / "web" / "osm" / f"{key}_healthcare_locations.csv"
            if not healthcare.is_file():
                progress("Downloading the default healthcare depot inventory")
                healthcare = DatasetDownloader(root).download_osm_healthcare_locations(county=county, state=state)
            progress("Downloading or reusing the county road graph")
            roads = DatasetDownloader(root).download_osm_road_edges(county=county, state=state)
            depots = _select_depots(_load_depots(healthcare), _load_stops(demand_csv, van_capacity=1000, service_minutes_per_visit=120), 5)
            stops = _load_stops(demand_csv, van_capacity=1000, service_minutes_per_visit=120)
            progress("Calculating road travel times and scheduling vans")
            travel = _road_travel_minutes(depots, stops, load_road_graph(roads), 40.0)
            plan = plan_routes(
                scenario.request.campaign_start_date or date.today().isoformat(), scenario.request.planning_horizon_days, fleet, depots, stops,
                RoutingOptions(1000, 480, solver_time_limit_seconds=.02), travel_minutes=travel,
            )
            output = demand_csv.parent / "vaccination_route_schedule.json"
            output.write_text(json.dumps(asdict(plan), default=str, indent=2), encoding="utf-8")
            progress("Rendering the interactive route map")
            mua = root / "web" / "hrsa" / f"{key}_mua.geojson"
            boundary = root / "web" / "osm" / f"{key}_boundary.json"
            map_path = demand_csv.parent / "vaccination_route_map.html"
            generate_vaccination_route_map(
                output, roads, healthcare, mua_geojson=mua if mua.is_file() else None,
                county_boundary_json=boundary if boundary.is_file() else None, output_path=map_path,
                location_ids={site_id: index for index, site_id in enumerate(sorted(selected.site_ids), start=1)},
            )
            self._open_visualization(map_path)
            feasibility = "partial" if plan.unscheduled_stops else "feasible"
            artifact = scenario.add_artifact(Artifact(kind="route_plan", producer="RoutingAgent", paths={"json": str(output.resolve()), "map": str(map_path.resolve())}, input_artifact_ids=[selected.artifact_id] if selected.artifact_id else [], summary={"county": county, "state": state, "solver_status": plan.solver_status, "ordering_method": plan.ordering_method, "scheduled_stops": len(plan.scheduled_stop_ids), "fleet": fleet, "horizon_days": scenario.request.planning_horizon_days, "depot_policy": "default healthcare depots"}))
            route = RouteArtifact(candidate_id=selected.id, artifact_id=artifact.id, feasibility=feasibility)
            scenario.routes[route.id] = route; scenario.touch()
            return [artifact.id], f"Generated and opened the route plan for {selected.id} using {fleet} vans; status {plan.solver_status}; stop ordering {plan.ordering_method}."

        return self.jobs.submit(scenario, "route_selected_triangle", work)

    def queue_route(self, scenario: Scenario, request: RouteRequest):
        if scenario.selected_candidate_id is None:
            raise ValueError("No candidate is selected. Use /select <candidate-id> before routing.")
        selected = scenario.candidates[scenario.selected_candidate_id]
        selected_sites = set(selected.site_ids)
        stops = [VaccinationStop(**item) for item in request.stops]
        for stop in stops:
            source_id = stop.stop_id.removeprefix("stop:").split("#", 1)[0]
            if source_id not in selected_sites:
                raise ValueError(f"Stop {stop.stop_id!r} is not part of the selected candidate {selected.id!r}")
        depots = [Depot(**item) for item in request.depots]

        def work() -> tuple[list[str], str]:
            plan = plan_routes(
                request.start_date, request.horizon_days, request.van_count, depots, stops,
                RoutingOptions(request.van_dose_capacity, request.daily_route_minutes),
            )
            output = Path(request.output_path); output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(asdict(plan), default=str, indent=2), encoding="utf-8")
            feasibility = "partial" if plan.unscheduled_stops else "feasible"
            artifact = scenario.add_artifact(Artifact(kind="route_plan", producer="RoutingAgent", paths={"json": str(output.resolve())}, input_artifact_ids=[selected.artifact_id] if selected.artifact_id else [], summary={"solver_status": plan.solver_status, "ordering_method": plan.ordering_method, "scheduled_stops": len(plan.scheduled_stop_ids)}))
            route = RouteArtifact(candidate_id=selected.id, artifact_id=artifact.id, feasibility=feasibility)
            scenario.routes[route.id] = route
            scenario.touch()
            return [artifact.id], f"Routing completed with status {plan.solver_status}; selected candidate remained {selected.id}."

        return self.jobs.submit(scenario, "route_selected_candidate", work)

    def queue_behavior_training(self, scenario: Scenario, *, population_csv: str, output_dir: str, campaign_horizon_days: int = 30, seed: int = 0):
        def work() -> tuple[list[str], str]:
            paths = train_vaccination_behavior(population_csv, output_dir, campaign_horizon_days=campaign_horizon_days, seed=seed)
            artifact = scenario.add_artifact(Artifact(kind="vaccination_behavior_model", producer="ABMAgent", paths={name: str(path.resolve()) for name, path in paths.items()}, seed=seed, summary={"campaign_horizon_days": campaign_horizon_days, "label": "synthetic behavioral scenario"}))
            behavior = BehaviorModelArtifact(artifact_id=artifact.id, calibration_label="synthetic behavioral scenario")
            scenario.behavior_models[behavior.id] = behavior
            scenario.touch()
            return [artifact.id], "Trained a synthetic vaccination-propensity model; review its calibration artifact before simulation."

        return self.jobs.submit(scenario, "train_vaccination_behavior", work)

    def link_abm(self, scenario: Scenario, behavior_model_path: str | Path) -> Path:
        """Register an existing proxy model and create a site-level uptake request.

        The generated request intentionally leaves the capacity assumptions
        visible and editable before the user submits the simulation job.
        """

        if scenario.selected_candidate_id is None:
            raise ValueError("Select a triangle profile before linking the ABM.")
        selected = scenario.candidates[scenario.selected_candidate_id]
        model_path = Path(behavior_model_path).resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Behavior model was not found: {model_path}")
        load_vaccination_behavior(model_path)  # validate its version and shape
        population = next((artifact.paths.get("csv") for artifact in scenario.artifacts.values()
                           if artifact.kind == "synthetic_population" and artifact.paths.get("csv")), None)
        if not population or not Path(population).is_file():
            raise ValueError("The active scenario has no usable synthetic population artifact.")
        if selected.demand_artifact_id and selected.demand_artifact_id in scenario.artifacts:
            demand_path = Path(scenario.artifacts[selected.demand_artifact_id].paths["csv"])
        else:
            frontier = scenario.artifacts.get(selected.artifact_id or "")
            demand_path = Path(frontier.paths.get("csv", "")).parent / selected.id / "site_demand_estimates.csv" if frontier else Path()
        if not demand_path.is_file():
            raise FileNotFoundError(f"Modeled site demand was not found for {selected.id}: {demand_path}")
        sites: dict[str, dict[str, object]] = {}
        with demand_path.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                site_id = (row.get("site_id") or "").strip()
                if not site_id or not row.get("longitude") or not row.get("latitude"):
                    continue
                sites[site_id] = {
                    "outlet_id": site_id, "kind": "van", "longitude": float(row["longitude"]),
                    "latitude": float(row["latitude"]), "daily_capacity": 1000, "open_days": [],
                }
        if not sites:
            raise ValueError(f"No coordinate-bearing sites were found in {demand_path}")
        location_ids = {site_id: index for index, site_id in enumerate(sorted(sites), start=1)}
        county, state = scenario.request.city, scenario.request.state
        parking_names: dict[str, str] = {}
        if county and state:
            key = DatasetDownloader._safe_name(f"{county}_{state}")
            parking_path = Path("data") / "web" / "osm" / f"{key}_parking_locations.csv"
            if parking_path.is_file():
                with parking_path.open(newline="", encoding="utf-8-sig") as handle:
                    parking_names = {
                        row["source_id"]: (row.get("name") or row.get("operator") or "").strip()
                        for row in csv.DictReader(handle) if (row.get("source_id") or "").strip()
                    }
        for site_id in sites:
            # Raw OSM keys remain internal; every map and result uses this
            # stable, compact ID for the selected candidate.
            sites[site_id]["label"] = f"Location {location_ids[site_id]}"
        existing = next((artifact for artifact in scenario.artifacts.values()
                         if artifact.kind == "vaccination_behavior_model" and artifact.paths.get("model") == str(model_path)), None)
        if existing is None:
            existing = scenario.add_artifact(Artifact(
                kind="vaccination_behavior_model", producer="ABMAgent", paths={"model": str(model_path)},
                summary={"label": "synthetic behavioral scenario", "proxy_target": "synthetic_population.vaccinated"},
            ))
            behavior = BehaviorModelArtifact(artifact_id=existing.id, calibration_label="synthetic behavioral scenario")
            scenario.behavior_models[behavior.id] = behavior
        request_dir = Path("data/deployment/abm") / scenario.scenario_id / selected.id
        request_dir.mkdir(parents=True, exist_ok=True)
        request_path = request_dir / "abm_uptake_request.json"
        request_path.write_text(json.dumps({
            "population_csv": str(Path(population).resolve()), "behavior_model_path": str(model_path),
            "outlets": list(sites.values()), "output_dir": str((request_dir / "abm_uptake").resolve()),
            "days": scenario.request.planning_horizon_days, "seeds": list(range(10)),
            "notes": "Review each outlet's daily_capacity and open_days before simulation. The ABM runs nine uptake-only seeds plus one integrated visualization seed; defaults are 1,000 doses/day and every day.",
        }, indent=2), encoding="utf-8")
        scenario.add_artifact(Artifact(kind="abm_uptake_request", producer="ABMAgent", paths={"json": str(request_path.resolve())}, input_artifact_ids=[existing.id, selected.artifact_id] if selected.artifact_id else [existing.id], summary={"candidate_id": selected.id, "site_count": len(sites), "default_daily_capacity": 1000, "seeds": 10}))
        scenario.touch()
        return request_path

    def queue_infection_comparison(self, scenario: Scenario, request: UptakeRequest):
        from uuid import uuid4
        from vaxim.abm.comparison import compare_infection, scheduled_outlets
        if scenario.selected_candidate_id is None:
            raise ValueError("Select a candidate before comparing infection outcomes.")
        candidate_id = scenario.selected_candidate_id
        route = next((item for item in reversed(list(scenario.routes.values())) if item.candidate_id == candidate_id), None)
        if route is None:
            raise ValueError("Route the selected plan before comparing its infection impact.")
        route_artifact = scenario.artifacts[route.artifact_id]
        mobility = next((artifact for artifact in reversed(list(scenario.artifacts.values())) if artifact.kind == "weekly_mobility"), None)
        if mobility is None:
            raise ValueError("Prepare mobility before comparing infection outcomes.")
        days = request.days or scenario.request.planning_horizon_days
        outlets = scheduled_outlets([VaccinationOutlet(**item) for item in request.outlets], Path(route_artifact.paths["json"]), days)
        output = Path(request.output_dir).parent / "infection_comparisons" / uuid4().hex

        def work(progress):
            paths = compare_infection(request.population_csv, request.behavior_model_path, mobility.paths["poi_csv"],
                                      outlets, output, days=days, progress=progress)
            summary = json.loads(paths["summary"].read_text(encoding="utf-8"))
            cache_key = simulation_cache_key(scenario, request, "infection_comparison")
            artifact = scenario.add_artifact(Artifact(kind="infection_comparison", producer="ABMAgent",
                paths={name: str(path.resolve()) for name, path in paths.items()},
                summary={"candidate_id": candidate_id, **summary, "demo_cache_key": cache_key}, input_artifact_ids=[route_artifact.id, mobility.id]))
            return [artifact.id], f"Compared with-plan and without-plan infection outcomes over {days} days using five paired seeds and {summary['agents_per_arm']} simulated agents per arm."

        return self.jobs.submit(scenario, "compare_infection", work)

    def queue_uptake(self, scenario: Scenario, request: UptakeRequest):
        if scenario.selected_candidate_id is None:
            raise ValueError("No candidate is selected. Use /select <candidate-id> before uptake simulation.")
        selected = scenario.candidates[scenario.selected_candidate_id]
        outlets = [VaccinationOutlet(**item) for item in request.outlets]
        route = next((item for item in reversed(list(scenario.routes.values())) if item.candidate_id == selected.id), None)
        if route is not None:
            from vaxim.abm.comparison import scheduled_outlets
            outlets = scheduled_outlets(outlets, Path(scenario.artifacts[route.artifact_id].paths["json"]), request.days or 30)
        for outlet in outlets:
            if outlet.kind == "van" and outlet.outlet_id not in selected.site_ids:
                raise ValueError(f"Van outlet {outlet.outlet_id!r} is not in selected candidate {selected.id!r}")

        def work(progress) -> tuple[list[str], str]:
            progress("Starting synthetic ABM uptake simulation")
            # The simulator owns one in-place progress bar.  Do not mirror each
            # tick into the managed-job message or the terminal monitor prints
            # a new line beside that bar.
            if len(request.seeds) != 10:
                raise ValueError("The ABM run requires exactly 10 seeds: nine uptake-only seeds and one integrated visualization seed.")
            if not scenario.request.city or not scenario.request.state:
                raise ValueError("The integrated uptake visualization requires an active county and state.")
            county_key = DatasetDownloader._safe_name(f"{scenario.request.city}_{scenario.request.state}")
            road_candidates = list((Path("data") / "web" / "osm").glob(f"{county_key}*road_edges.csv"))
            if not road_candidates:
                progress("Downloading the county road graph for the integrated visualization")
                road_candidates = [DatasetDownloader("data").download_osm_road_edges(
                    county=scenario.request.city, state=scenario.request.state,
                )]
            mobility_artifact = next((artifact for artifact in reversed(list(scenario.artifacts.values())) if artifact.kind == "weekly_mobility"), None)
            if mobility_artifact is None:
                raise ValueError("The ABM run requires the prepared weekly mobility artifact")
            poi_csv = Path(mobility_artifact.paths["poi_csv"])
            if not poi_csv.is_file():
                progress("Restoring the county mobility POI catalog for the ABM")
                poi_csv = DatasetDownloader("data").download_mobility_poi_catalog(
                    county=scenario.request.city, state=scenario.request.state,
                )
                mobility_artifact.paths["poi_csv"] = str(poi_csv.resolve())
            boundary = Path("data") / "web" / "osm" / f"{county_key}_boundary.json"
            mua = Path("data") / "web" / "hrsa" / f"{county_key}_mua.geojson"
            paths = run_integrated_uptake(
                request.population_csv, request.behavior_model_path, outlets, request.output_dir, poi_csv, road_candidates[0],
                mua_geojson=mua if mua.is_file() else None,
                county_boundary_json=boundary if boundary.is_file() else None,
                days=request.days or 30, seeds=request.seeds,
            )
            progress("Rendering the uptake flow map")
            map_path, mobility_map_path = paths["uptake_map"], paths["animation"]
            progress("Opening the uptake and integrated SEIRD maps")
            self._open_visualization(map_path)
            self._open_visualization(mobility_map_path)
            cache_key = simulation_cache_key(scenario, request, "uptake_simulation")
            artifact = scenario.add_artifact(Artifact(kind="uptake_simulation", producer="ABMAgent", paths={**{name: str(path.resolve()) for name, path in paths.items()}, "map": str(map_path.resolve()), "mobility_map": str(mobility_map_path.resolve())}, input_artifact_ids=[selected.artifact_id] if selected.artifact_id else [], summary={"candidate_id": selected.id, "label": "synthetic behavioral scenario", "integrated_seed": request.seeds[-1], "uptake_only_seeds": request.seeds[:-1], "demo_cache_key": cache_key}))
            behavior_id = next((key for key, value in scenario.behavior_models.items() if scenario.artifacts[value.artifact_id].paths.get("model") == str(Path(request.behavior_model_path).resolve())), "external")
            simulation = SimulationArtifact(artifact_id=artifact.id, candidate_id=selected.id, behavior_model_id=behavior_id)
            scenario.simulations[simulation.id] = simulation
            scenario.touch()
            return [artifact.id], "Completed nine uptake-only seeds and one integrated SEIRD animation seed; opened the OD uptake and interactive animation maps."

        return self.jobs.submit(scenario, "simulate_uptake", work)
