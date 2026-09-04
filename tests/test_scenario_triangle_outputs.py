from pathlib import Path

from vaxim.deployment.operations import TriangleRequest, _scenario_triangle_output_dir
from vaxim.deployment.scenario import Scenario


def test_triangle_outputs_are_isolated_by_scenario(tmp_path: Path) -> None:
    request = TriangleRequest(
        county="Hinds County",
        state="MS",
        trip_legs_csv="legs.csv",
        poi_csv="pois.csv",
        population_csv="population.csv",
        output_dir=str(tmp_path / "split_triangle"),
    )
    hinds = Scenario(scenario_id="hinds")
    cook = Scenario(scenario_id="cook")

    assert _scenario_triangle_output_dir(hinds, request) == tmp_path / "split_triangle" / "hinds"
    assert _scenario_triangle_output_dir(cook, request) == tmp_path / "split_triangle" / "cook"
