"""Repair saved map backgrounds without rerunning planning or simulations."""
from pathlib import Path
import json

from vaxim.visualization.basemaps import refresh_saved_map
from vaxim.visualization.population_map import refresh_population_basemap


def main():
    repaired = set()
    for scenario_path in Path(".vaxim/scenarios").rglob("*.json"):
        scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
        for artifact in scenario.get("artifacts", {}).values():
            for name, path in artifact["paths"].items():
                target = Path(path)
                if target in repaired or target.suffix != ".html" or not target.is_file():
                    continue
                if artifact["kind"] in {"candidate_map", "route_plan", "uptake_simulation"}:
                    if refresh_saved_map(target):
                        repaired.add(target)
                elif artifact["kind"] == "synthetic_population" and refresh_population_basemap(target, None):
                    repaired.add(target)
    for target in [*Path("data").glob("*_synthetic_population_map.html"), *Path("data/views").rglob("*.html")]:
        if target not in repaired and refresh_population_basemap(target, None):
            repaired.add(target)
    print(f"Repaired {len(repaired)} saved map backgrounds without computing new scenario results.")


if __name__ == "__main__":
    main()
