"""Tool definitions and implementations exposed to the workflow LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import gemini as g
from .models import DeploymentReport, DeploymentRequest
from .services import DeploymentServices
from .validation import VaccineEligibilityChecker
from .workflow_models import WorkflowRun


def _declaration(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required or []},
    }


class DeploymentToolRegistry:
    """The only route by which an LLM may perform workflow operations."""

    def __init__(self, services: DeploymentServices, checker: VaccineEligibilityChecker | None = None) -> None:
        self.services = services
        self.checker = checker or VaccineEligibilityChecker()

    @property
    def declarations(self) -> list[dict[str, Any]]:
        return [
            _declaration("update_request", "Record facts the user supplied about the deployment request. Never invent values.", {
                "city": {"type": "string"}, "state": {"type": "string"}, "outbreak": {"type": "string"},
                "mobile_units": {"type": "integer"}, "major_supplier": {"type": "string"},
                "equity_weight": {"type": "number"}, "planning_horizon_days": {"type": "integer"},
                "population_sample_size": {"type": "integer"}, "notes": {"type": "string"},
                "vaccine_name": {"type": "string"}, "eligible_min_age": {"type": "integer"},
                "coverage_target": {"type": "number"}, "equity_floor": {"type": "number"},
                "resource_budget": {"type": "number"}, "protected_groups": {"type": "array", "items": {"type": "string"}},
                "optimizer_data_path": {"type": "string"}, "solver_time_limit_seconds": {"type": "integer"},
                "solver_seed": {"type": "integer"}, "campaign_start_date": {"type": "string"},
                "depot_ids": {"type": "array", "items": {"type": "string"}},
                "required_stop_ids": {"type": "array", "items": {"type": "string"}},
                "optional_stop_ids": {"type": "array", "items": {"type": "string"}},
                "desert_coverage_floor": {"type": "number"}, "maximum_equity_gap": {"type": "number"},
                "maximum_resident_travel_minutes": {"type": "integer"},
                "maximum_stops_per_van_per_day": {"type": "integer"},
            }),
            _declaration("ask_user", "Pause the workflow and ask one concise question needed to proceed.", {"question": {"type": "string"}}, ["question"]),
            _declaration("validate_location", "Validate the current city and US state before research.", {}),
            _declaration("check_vaccine_eligibility", "Validate the outbreak as infectious and check whether a preventive vaccine is available.", {}),
            _declaration("search_web", "Search public web sources for evidence. Prefer official public-health sources.", {"query": {"type": "string"}, "num_results": {"type": "integer"}}, ["query"]),
            _declaration("fetch_page", "Fetch a public http(s) page when a search result needs verification.", {"url": {"type": "string"}}, ["url"]),
            _declaration("research_outbreak", "Create a cited epidemiology brief after location and vaccine eligibility pass.", {}),
            _declaration("generate_population", "Generate or retrieve the synthetic population after research is complete.", {}),
            _declaration("optimize_deployment", "Generate up to three deployment candidates after population generation.", {}),
            _declaration("simulate_candidates", "Run the simulator for validated deployment candidates.", {}),
            _declaration("write_report", "Create a decision report from the cited research and completed simulation results.", {}),
            _declaration("refine_from", "Invalidate a stage and downstream artifacts after the user asks for a refinement.", {"stage": {"type": "string", "enum": ["research", "population", "optimizer", "simulator", "report"]}}, ["stage"]),
        ]

    def execute(self, name: str, args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        """Run one validated tool call and return JSON-safe data to the LLM."""
        try:
            method = getattr(self, f"_{name}")
        except AttributeError:
            return {"error": f"Unknown deployment tool: {name}"}
        try:
            result = method(args, run)
            run.touch()
            return result
        except Exception as exc:
            error = {"tool": name, "error_type": type(exc).__name__, "message": str(exc)}
            run.errors.append(error)
            return {"error": error}

    def _update_request(self, args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        fields = {key: value for key, value in args.items() if value is not None}
        # Validate tool arguments before storing them. ``model_copy(update=...)``
        # intentionally skips Pydantic validation, so merge plain dictionaries.
        changed = {key for key, value in fields.items() if getattr(run.request, key) != value}
        run.request = DeploymentRequest.model_validate({**run.request.model_dump(), **fields})
        # Invalidate from the earliest genuinely affected stage. This makes a
        # post-report equity or resource refinement inexpensive and resumable.
        if changed & {"city", "state", "outbreak", "population_sample_size"}:
            run.clear_from("research")
        elif changed & {
            "mobile_units", "major_supplier", "equity_weight", "planning_horizon_days",
            "vaccine_name", "eligible_min_age", "coverage_target", "equity_floor",
            "resource_budget", "protected_groups", "optimizer_data_path",
            "solver_time_limit_seconds", "solver_seed", "campaign_start_date",
            "depot_ids", "required_stop_ids", "optional_stop_ids", "desert_coverage_floor",
            "maximum_equity_gap", "maximum_resident_travel_minutes", "maximum_stops_per_van_per_day",
        }:
            run.clear_from("optimizer")
        elif changed & {"notes"}:
            run.clear_from("report")
        if changed & {"city", "state"}:
            run.location_valid = None
        if changed & {"outbreak"}:
            run.vaccine_eligible = None
        return {"request": run.request.model_dump(), "missing_fields": run.request.missing_required_fields()}

    def _ask_user(self, args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        run.status = "waiting_for_user"
        run.pending_question = args["question"].strip()
        return {"waiting_for_user": True, "question": run.pending_question}

    def _validate_location(self, _args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        if not run.request.city or not run.request.state:
            return {"valid": False, "error": "city and state are required"}
        valid = self.checker.validate_location(run.request.city, run.request.state)
        run.location_valid = valid
        return {"valid": valid, "city": run.request.city, "state": run.request.state}

    def _check_vaccine_eligibility(self, _args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        if not run.request.outbreak:
            return {"eligible": False, "error": "outbreak is required"}
        infectious = self.checker.is_infectious_disease(run.request.outbreak)
        if not infectious:
            run.vaccine_eligible = False
            return {"eligible": False, "infectious": False, "message": "The supplied outbreak is not an infectious disease in WHO ICD-11."}
        # The LLM has a dedicated, evidence-bound decision rather than a hardcoded list.
        from pydantic import BaseModel

        class VaccineResult(BaseModel):
            has_vaccine: bool
            explanation: str | None = None

        result = self.services.llm.structured(
            "Determine whether a preventive vaccine is currently available for this infectious disease. "
            "Do not count treatment or post-exposure prophylaxis. State uncertainty plainly.\n\n"
            f"Disease: {run.request.outbreak}",
            VaccineResult,
        )
        run.vaccine_eligible = result.has_vaccine
        return {"eligible": result.has_vaccine, "infectious": True, "has_vaccine": result.has_vaccine, "explanation": result.explanation}

    def _search_web(self, args: dict[str, Any], _run: WorkflowRun) -> dict[str, Any]:
        _, results = g.web_search(args["query"], int(args.get("num_results", 5)))
        return {"results": [{"title": title, "url": url, "snippet": snippet} for title, url, snippet in results]}

    def _fetch_page(self, args: dict[str, Any], _run: WorkflowRun) -> dict[str, Any]:
        url = args["url"]
        if not url.startswith(("https://", "http://")):
            return {"error": "Only http(s) URLs are allowed."}
        return {"url": url, "text": g.fetch_url(url, limit=12000)}

    def _research_outbreak(self, _args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        request = run.request
        if request.missing_required_fields():
            return {"error": "Complete intake before research."}
        if run.location_valid is not True:
            return {"error": "A valid city and state are required before research."}
        if run.vaccine_eligible is not True:
            return {"error": "Vaccine eligibility must pass before research or deployment planning."}
        brief = self.services.research(request)
        if not brief.sources:
            return {"error": "Research adapter returned no cited sources."}
        run.research = brief
        run.clear_from("population")
        return {"research": brief.model_dump(mode="json")}

    def _generate_population(self, _args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        if run.research is None:
            return {"error": "Research must complete before population generation."}
        path = self.services.load_population(run.request)
        if not path.is_file():
            return {"error": f"Population loader returned no file: {path}"}
        run.population_path = str(path.resolve())
        run.clear_from("optimizer")
        return {"population_path": run.population_path}

    def _optimize_deployment(self, _args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        if run.research is None or run.population_path is None:
            return {"error": "Research and population generation must complete before optimization."}
        plans = self.services.optimizer(run.request, run.research, Path(run.population_path))
        if not 1 <= len(plans) <= 3:
            return {"error": "Optimizer must return one to three candidate plans."}
        run.candidates = plans
        run.clear_from("simulator")
        return {"candidates": [plan.model_dump(mode="json") for plan in plans]}

    def _simulate_candidates(self, _args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        if run.research is None or run.population_path is None or not run.candidates:
            return {"error": "Research, population, and candidates are required before simulation."}
        results = [self.services.simulate(plan, run.request, run.research, Path(run.population_path)) for plan in run.candidates]
        run.simulations = results
        run.clear_from("report")
        return {"simulations": [result.model_dump(mode="json") for result in results]}

    def _write_report(self, _args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        if run.research is None or not run.candidates or not run.simulations:
            return {"error": "Research, candidates, and simulations are required before reporting."}
        from .gemini import json_for_prompt

        prompt = """Write a careful vaccination-deployment decision report in Markdown.
Use only the supplied inputs/results. Compare every candidate, identify who benefits
and who may be missed, and make one recommendation. Keep modeled estimates clearly
labeled. Include a compact Sources section using the provided URLs. Do not claim
causality beyond the simulation output and mention its caveats.

Request: {request}
Epidemiology evidence: {research}
Candidates: {candidates}
Simulation results: {simulations}""".format(
            request=json_for_prompt(run.request), research=json_for_prompt(run.research),
            candidates=json_for_prompt(run.candidates), simulations=json_for_prompt(run.simulations),
        )
        run.final_report = self.services.llm.structured(prompt, DeploymentReport).report
        run.status = "complete"
        run.pending_question = None
        return {"report": run.final_report}

    def _refine_from(self, args: dict[str, Any], run: WorkflowRun) -> dict[str, Any]:
        stage = args["stage"]
        run.clear_from(stage)
        run.status = "running"
        run.pending_question = None
        run.revision_count += 1
        return {"refinement_started": stage, "revision_count": run.revision_count}
