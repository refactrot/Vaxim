# Placement and routing

## Mobile vaccination-van placement

`vaxim.deployment.optimizer` implements a ClientCover radius-search model
for a completed weekly mobility run. An agent is covered if any activity POI
they visit is within the selected geodesic radius of an existing healthcare
location or a selected non-garage parking location. Healthcare locations are
fixed coverage and do not consume the mobile-van budget.

The solver uses exact OR-Tools set cover at each candidate radius and binary
searches the sorted unique activity-to-facility distances for every requested
budget. It defaults to full coverage; `--coverage-target 0.95` allows five
percent of clients to remain uncovered. The frontier CSV has one row per van,
with rows for each budget joined by `solution_id`.

### Fixed ε-constraint triangle frontier

`--epsilon-triangle-frontier` returns ten fixed coverage / MUA-P desert /
resource policy profiles. Desert clients are people whose synthetic home lies
in an HRSA MUA/P polygon; their coverage is still measured at routine activity
POIs. Each profile sets explicit minimum overall coverage, minimum MUA/P
coverage, and a fleet cap, then finds the smallest feasible common radius.
Resources mean fewer vans. The output preserves infeasible profiles and marks
duplicate site plans rather than silently replacing them.

Run the fixed ε-constraint optimizer directly from the repository root.

```console
python -m vaxim.deployment.optimizer \
  --epsilon-triangle-frontier --county "King County" --state WA \
  --trip-legs output/King_County_WA_week/weekly_trip_legs.csv \
  --pois data/web/mobility/King_County_WA_pois.csv \
  --population data/King_County_WA_synthetic_population.csv \
  --output output/King_County_WA_week/epsilon_triangle.csv \
  --k-min 1 --k-max 6 \
  --coverage-min 0.70 --coverage-max 0.95 \
  --desert-coverage-min 0.50 --desert-coverage-max 0.95
```

### Split-fleet placement

The split-fleet workflow uses the same ten profile weights to allocate vans
between routine coverage and MUA access. The resource weight reduces the total
fleet size. On Windows, run the
[split-triangle launcher](../scripts/windows/run_split_triangle_frontier.bat)
after completing weekly mobility. It writes the frontier CSV, interactive
triangle map, and trade-off plots. The historical root launcher
`run_epsilon_triangle_frontier.bat` also starts this workflow.

```powershell
.\scripts\windows\run_split_triangle_frontier.bat "King County" WA 1 6
```

To compare fleet budgets with a fixed MUA van fraction, use
[run_split_fleet_optimizer.bat](../scripts/windows/run_split_fleet_optimizer.bat).
The resulting `total_k*` directories contain site demand inputs for routing.

```powershell
.\scripts\windows\run_split_fleet_optimizer.bat "King County" WA 2 6 0.33
```

### Routine-path optimizer options

For large counties, the optimizer automatically applies greedy activity-location
clustering only when the estimated activity-to-facility pair count exceeds
10 million. The default clustering radius is 250 m; adjust it with
`--max-distance-pairs` and `--cluster-radius-km` when needed.
Use `--disable-clustering` to preserve original activity locations while
letting the spatial index handle large inputs; the full pipeline uses this
mode by default.

Passing `--sensitivity-analysis` to the optimizer CLI additionally writes sensitivity frontiers for 100% routine-path
coverage and for the configured coverage target without fixed healthcare
coverage. `coverage_concentration.csv` reports, for each solution, how many
serviced activity POIs greedily account for 95% of physically covered clients.
The full pipeline does not enable sensitivity analysis by default. It sets a
30-second CP-SAT limit for each radius test (not for the entire workflow); a
`FEASIBLE` status is a valid solution that was not proven minimum within that
limit, while `OPTIMAL` is proven minimum.

```console
python -m vaxim.deployment.optimizer \
  --county "King County" --state WA \
  --trip-legs output/King_County_WA_week/weekly_trip_legs.csv \
  --pois data/web/mobility/King_County_WA_pois.csv \
  --output output/King_County_WA_week/mobile_van_pareto_frontier.csv \
  --k-min 1 --k-max 10 --coverage-target 1.0
```

Generate an interactive map for any one-based frontier CSV row; it resolves
the row's full `solution_id`, so every van in that solution is shown alongside
all existing healthcare locations.

```python
from vaxim.visualization.placement_maps import generate_optimizer_map

generate_optimizer_map(
    "output/King_County_WA_week/mobile_van_pareto_frontier.csv",
    "data/web/osm/King_County_WA_healthcare_locations.csv",
    row_number=1,
)
```

For a fresh county, [run_full_mobile_van_pipeline.bat](../scripts/windows/run_full_mobile_van_pipeline.bat)
runs the complete population, weekly mobility, validation, facility-download,
optimizer, and map workflow. Provide the county and state; optional arguments
set the inclusive van-budget range and coverage target:

```console
.\scripts\windows\run_full_mobile_van_pipeline.bat "Catron County" NM 1 6 0.95
```

Its final step writes `mobile_van_pareto_frontier.png` and one interactive
HTML map for each distinct optimizer solution in the frontier CSV.

For a bounded pilot in a large county, pass a sixth population-size argument:

```console
.\scripts\windows\run_full_mobile_van_pipeline.bat "Cook County" IL 1 6 0.95 10000
```

## Operational vehicle routing

Use `vaxim-route --help` (or `python -m vaxim.routing_cli --help`) for direct
scheduling from site-demand and depot CSVs.

On Windows, the [scheduling launcher](../scripts/windows/run_vaccination_scheduler.bat)
also produces a route map from a previously optimized split-fleet plan. Supply
the campaign start date and use `SITE_PLAN_K` to identify the placement output.

```powershell
.\scripts\windows\run_vaccination_scheduler.bat "County Name" ST SITE_PLAN_K VAN_COUNT START_DATE [HORIZON_DAYS] [VAN_CAPACITY] [SERVICE_MINUTES]
```

`vaxim.routing` turns operator-approved stops into a dated van schedule. It is
separate from the county-scale placement optimizer: every supplied stop is
scheduled once in the requested horizon, or is returned with an explicit reason
when it cannot fit. Vans return to a provided depot to reload between trips.

```python
from vaxim.routing import Depot, RoutingOptions, VaccinationStop, plan_routes

plan = plan_routes(
    "2026-09-01", 14, 3,
    [Depot("hospital-a", 47.61, -122.34)],
    [VaccinationStop("library", 47.60, -122.31, doses_required=75, service_minutes=120)],
    RoutingOptions(van_dose_capacity=100, daily_route_minutes=480),
    travel_minutes={"hospital-a|library": 12, "library|hospital-a": 12},
)
```

Use directed ``"from|to"`` (or ``(from, to)``) minute entries for road-routing
data. Missing entries fall back to a clearly labelled Haversine/speed estimate.
The OR-Tools result is a fast best-feasible schedule, not a proof of global
optimality.

To obtain an auditable local road graph, use
`DatasetDownloader("data").download_osm_road_edges(county="King County", state="WA")`.
It caches directed OSM `highway` edges for the county's Nominatim bounding box;
these edge geometries still need a road-router or speed model to become a
travel-time matrix.

For a graph path between two ``(latitude, longitude)`` points, call
`shortest_path(edges_csv, start_latlon, end_latlon)` from `vaxim.routing`.
It snaps both coordinates to the nearest graph nodes and returns the ordered
directed OSM node IDs using A* with `length_meters` as cost.
