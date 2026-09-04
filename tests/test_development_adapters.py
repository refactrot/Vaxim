from pathlib import Path

from vaxim.deployment.adapters import development_optimizer, development_simulator
from vaxim.deployment.models import DeploymentRequest, EpidemiologyBrief, EvidenceSource


def test_development_adapters_are_explicitly_non_operational() -> None:
    request = DeploymentRequest(city="Seattle", state="WA", outbreak="measles", mobile_units=2, equity_weight=0.8)
    evidence = EpidemiologyBrief(
        disease="measles", city="Seattle", state="WA", prevalence_summary="x", transmission_summary="x",
        epidemic_phase="x", sources=[EvidenceSource(title="x", url="https://example.org")],
    )
    plans = development_optimizer(request, evidence, Path("population.csv"))
    result = development_simulator(plans[0], request, evidence, Path("population.csv"))
    assert len(plans) == 2
    assert result.metrics["simulation_status"] == "not_run"
