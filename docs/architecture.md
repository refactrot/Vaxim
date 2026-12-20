# Module ownership

The public entry points remain `DatasetDownloader`, `SyntheticPopulationGenerator`,
`MasterAgent`, and the placement/routing APIs. Internal modules separate source
acquisition, population stages, spatial inputs, and rendering without changing
those public class imports.

| Area | Owner |
| --- | --- |
| County acquisition orchestration, shared HTTP/cache operations | `preprocessing/data_downloader.py` |
| ACS/PUMS/tract/LODES acquisition | `preprocessing/download_census.py` |
| Housing, roads, activity POIs, healthcare acquisition | `preprocessing/download_osm.py` |
| HRSA normalization and OSM inventory helpers | `preprocessing/download_healthcare.py` |
| Population fitting and pipeline orchestration | `preprocessing/population_generator.py` |
| Shared population records | `preprocessing/population_types.py` |
| PUMS enrichment, housing, workplace assignment, county geometry | `preprocessing/population_demographics.py`, `population_housing.py`, `population_workplaces.py`, `population_geography.py` |
| Dispatcher and specialist execution | `deployment/agents.py` |
| Structured intent schemas and authorization/parsing helpers | `deployment/agent_contracts.py`, `agent_intent.py` |
| Placement solvers and CLI | `deployment/optimizer.py` |
| Split-fleet placement and triangle CLI | `deployment/dual_optimizer.py` |
| Placement input records, geometry, distance index | `deployment/optimizer_inputs.py` |
| Van scheduling and CSV command-line interface | `routing.py`, `routing_cli.py` |
| Placement maps and diagnostic charts | `visualization/placement_maps.py`, `placement_plots.py` |
| Road-routed schedule maps | `visualization/route_maps.py` |
| Uptake flows and straight-line mobility viewer | `visualization/uptake_maps.py` |
| NHTS validation charts and image tinting | `visualization/mobility_plots.py`, `images.py` |
| Population maps and tract validation choropleths | `visualization/population_map.py`, `uptake_validation_maps.py` |
| Tick-trace road animation and bundled renderer integration | `abm/visualization.py`, `abm/_vendor/assip26/` |
| Browser UI and branding images | `deployment/ui/` |

`deployment/visualizations.py` re-exports the supported rendering functions for
existing callers. Shared optimizer types and agent intent contracts likewise
remain importable from their original modules. The deliberately nonfunctional
campaign-inventory optimizer and production adapter are removed; use the
mobility placement API and `vaxim.routing` instead.

Downloader and population mixins are implementation details, not standalone
services: they access the parent object's configured paths, random generator,
and helper methods. No algorithms are copied into generated output directories.

A fresh county run reuses existing source files unless refresh is requested.
Refresh updates requested source files, which can include shared state/national
data, without clearing the web directory. Tests cover preservation of another
county's files for both cached and refreshed runs.

The automated suite belongs under `tests/`. Manual network checks belong under
`scripts/`. Windows workflow implementations live in
[`scripts/windows/`](../scripts/windows/) and the original root batch launchers
forward to them. Saved scenarios, downloaded inputs, trained models, and
generated research outputs are local artifacts and stay out of the package and Git.
