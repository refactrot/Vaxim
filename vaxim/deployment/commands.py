"""Deterministic slash-command adapter for the shared specialist registry."""

from __future__ import annotations

import json
from pathlib import Path

from .operations import MobilityRequest, PopulationRequest, RouteRequest, TriangleRequest, UptakeRequest
from .runtime import AgentContext, ScenarioToolRegistry, SpecialistToolError, ToolFailure
from .scenario import Artifact


class CommandAdapter:
    """Translate commands into the same guarded tools used by natural language."""

    def __init__(self, registry: ScenarioToolRegistry) -> None:
        self.registry = registry

    @staticmethod
    def _failure(context: AgentContext, command: str, failure: ToolFailure) -> str:
        context.scenario.add_artifact(Artifact(
            kind="tool_error", producer="CommandAdapter",
            summary={"command": command, "error_code": failure.code, "diagnostic": failure.diagnostic or ""},
        ))
        context.store.save(context.scenario)
        return f"Cannot run {command}: {failure.message}"

    @staticmethod
    def _payload(remainder: str) -> dict:
        if not remainder:
            raise ValueError("A request JSON path is required.")
        return json.loads(Path(remainder.strip('"')).read_text(encoding="utf-8"))

    def execute(self, command: str, remainder: str, context: AgentContext) -> str:
        scenario = context.scenario
        context.registry = self.registry
        try:
            if command == "/status":
                return self.registry.inspect(context, "status").summary
            if command == "/artifacts":
                return self.registry.inspect(context, "artifacts").summary
            if command == "/jobs":
                return self.registry.inspect(context, "jobs").summary
            if command == "/job":
                if not remainder:
                    return "Usage: /job <id>"
                job = scenario.jobs.get(remainder)
                return job.model_dump_json(indent=2) if job else f"Unknown job {remainder!r}."
            if command == "/show" and remainder.casefold() == "candidates":
                return self.registry.inspect(context, "candidates").summary
            if command == "/select":
                if not remainder:
                    return "Usage: /select <candidate-id>"
                context.authorizations.add("select_candidate")
                return self.registry.select_candidate(context, remainder).summary
            if command == "/cancel":
                job_id = remainder
                if not job_id:
                    active = context.active_job
                    if active is None:
                        return "No active job to cancel."
                    job_id = active.id
                context.authorizations.add("cancel")
                return self.registry.cancel(context, job_id).summary
            if command == "/link-abm":
                if not remainder:
                    return "Usage: /link-abm <behavior-model.json>"
                validation = self.registry.validate(context)
                if validation.blockers:
                    return validation.summary + " " + " ".join(validation.blockers)
                context.authorizations.add("link_abm")
                return self.registry.link_abm(context, remainder.strip('"')).summary

            payload = self._payload(remainder)
            validation = self.registry.validate(context)
            if validation.blockers:
                return validation.summary + " " + " ".join(validation.blockers)
            if command == "/population":
                context.authorizations.add("prepare_population")
                result = self.registry.prepare_population(context, PopulationRequest.model_validate(payload))
            elif command == "/mobility":
                context.authorizations.add("prepare_mobility")
                result = self.registry.prepare_mobility(context, MobilityRequest.model_validate(payload))
            elif command == "/triangle":
                context.authorizations.add("optimize")
                result = self.registry.optimize(context, TriangleRequest.model_validate(payload))
            elif command == "/route":
                context.authorizations.add("route")
                result = self.registry.route(context, RouteRequest.model_validate(payload))
            elif command == "/train-behavior":
                context.authorizations.add("train_behavior")
                result = self.registry.train_behavior(
                    context, population_csv=payload["population_csv"], output_dir=payload["output_dir"],
                    campaign_horizon_days=int(payload.get("campaign_horizon_days", 30)), seed=int(payload.get("seed", 0)),
                )
            elif command == "/simulate-uptake":
                context.authorizations.add("simulate_uptake")
                result = self.registry.simulate_uptake(context, UptakeRequest.model_validate(payload))
            else:
                return "Unknown command. Use /help."
            job_id = result.job_ids[0] if result.job_ids else None
            if job_id:
                job = scenario.jobs[job_id]
                return f"Queued {job.kind}: {job.id}. Use /job {job.id} or /jobs to inspect it."
            return result.summary
        except SpecialistToolError as exc:
            return self._failure(context, command, exc.failure)
        except Exception as exc:
            return self._failure(context, command, ToolFailure(
                code="command_failed", message="The command could not be completed.",
                diagnostic=f"{type(exc).__name__}: {exc}", retryable=True,
            ))
