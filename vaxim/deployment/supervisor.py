"""Bounded, scenario-backed supervision for autonomous Vaxim turns.

The supervisor is intentionally not a general tool-using agent.  It only
queues existing specialists through the established registry and records a
compact, user-visible operational rationale after every checked action.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from pathlib import Path

from .agent_contracts import SpecialistTask, TurnIntent
from .agent_intent import _action_dependencies, _authorized_actions, _routing_candidate
from .agents import AgentResult, MasterAgent
from .runtime import AgentContext
from .scenario import Artifact, AutonomousRun, AutonomousStep, Scenario


ProgressNote = Callable[[str], None]
FinalResponse = Callable[[str, Scenario], str | None]

_ACTION_ORDER = (
    "research", "prepare_population", "prepare_mobility", "optimize", "import_frontier",
    "select_candidate", "route", "train_behavior", "simulate_uptake", "compare_infection", "inspect",
)
_ACTION_OWNER = {
    "research": "research", "prepare_population": "data", "prepare_mobility": "data",
    "optimize": "optimize", "import_frontier": "optimize",
    "select_candidate": "route", "route": "route",
    "train_behavior": "abm", "link_abm": "abm", "simulate_uptake": "abm",
    "compare_infection": "abm",
    "inspect": "results",
}


class AutonomousSupervisor:
    """Run no more than five specialist action-and-check cycles per prompt."""

    def __init__(
        self,
        *,
        master: MasterAgent,
        scenario: Scenario,
        store,
        operations,
        jobs,
        registry,
        behavior_model_resolver=None,
        progress_note: ProgressNote | None = None,
        final_response: FinalResponse | None = None,
        max_job_idle_seconds: float = 3600,
    ) -> None:
        self.master = master
        self.scenario = scenario
        self.store = store
        self.operations = operations
        self.jobs = jobs
        self.registry = registry
        self.behavior_model_resolver = behavior_model_resolver
        self.progress_note = progress_note or (lambda _text: None)
        self.final_response = final_response
        self.max_job_idle_seconds = max_job_idle_seconds

    def _note(self, text: str) -> None:
        self.progress_note(text)

    def _context(self, message: str, intent: TurnIntent) -> AgentContext:
        return AgentContext(
            scenario=self.scenario,
            store=self.store,
            operations=self.operations,
            jobs=self.jobs,
            user_message=message,
            llm=self.master.llm,
            registry=self.registry,
            turn_intent=intent,
            authorizations=_authorized_actions(intent, message, self.scenario),
            status_callback=self.master.status_callback,
            behavior_model_resolver=self.behavior_model_resolver,
        )

    def _plan(self, message: str, intent: TurnIntent, *, deferred: list[AutonomousStep] | None = None) -> AutonomousRun:
        if deferred is not None:
            # A follow-up may both answer a pending question and add work.
            # Keep the saved authorization and merge the new semantic actions.
            deferred = [step.model_copy(deep=True) for step in deferred]
            for action in _ACTION_ORDER:
                if action not in _authorized_actions(intent, message, self.scenario):
                    continue
                owner = _ACTION_OWNER[action]
                existing = next((step for step in deferred if step.specialist == owner
                                 and ((action == "compare_infection") == ("compare_infection" in step.actions))), None)
                if existing is None:
                    deferred.append(AutonomousStep(specialist=owner, intent=message, actions=[action]))
                elif action not in existing.actions:
                    existing.actions.append(action)
            run = AutonomousRun(
                prompt=message,
                plan_summary="Continue the previously deferred, explicitly authorized checked actions.",
                steps=[step.model_copy(deep=True, update={"status": "queued", "check": ""}) for step in deferred],
            )
            self._remember_routing_inputs(run, intent)
            self.scenario.autonomous_runs[run.id] = run
            self.scenario.touch(); self.store.save(self.scenario)
            return run
        authorized = _authorized_actions(intent, message, self.scenario)
        if intent.plan_requested:
            authorized.update({"prepare_population", "optimize", "route"})
        grouped: dict[str, list[str]] = {}
        for action in _ACTION_ORDER:
            if action not in authorized:
                continue
            owner = _ACTION_OWNER[action]
            grouped.setdefault("infection" if action == "compare_infection" else owner, []).append(action)
        # link_abm is an internal prerequisite performed by ABMAgent as part
        # of simulate_uptake, not a separate visible action/check cycle.
        tasks = [
            SpecialistTask(specialist=_ACTION_OWNER[actions[0]], intent=message, actions=actions)
            for owner, actions in grouped.items()
        ]
        # Validation is a safe prerequisite check, not a user-authorized
        # write. Recheck an explicitly named bare place even if the scenario
        # previously validated it, because the user may mean its namesake county.
        validation = self._agent_for("validation")
        target = f"{self.scenario.request.city}, {self.scenario.request.state}"
        disease = (self.scenario.request.outbreak or "").casefold()
        validated = any(
            artifact.kind == "study_validation"
            and artifact.summary.get("location", {}).get("name") == target
            and artifact.summary.get("location", {}).get("valid") is True
            and (artifact.summary.get("disease", {}).get("disease") or "") == disease
            and (not disease or artifact.summary.get("disease", {}).get("has_vaccine") is True)
            for artifact in self.scenario.artifacts.values()
        )
        unqualified_place = bool(
            intent.city and intent.state
            and (not intent.geography_scope if intent.model_parsed else (
                not re.search(r"\b(?:County|City)$", intent.city, re.I)
                and not re.search(r"\bcity\s+of\s+" + re.escape(intent.city) + r"\b", message, re.I)
            ))
        )
        validation_needed = validation is not None and (not validated or unqualified_place)
        if tasks and validation_needed:
            tasks.insert(0, SpecialistTask(specialist="validation", intent="Validate the stated study geography."))
        run = AutonomousRun(
            prompt=message,
            plan_summary=intent.plan_summary or (
                "Update the saved scenario, then run only explicitly requested "
                "specialist work whose prerequisites are satisfied."
            ),
            steps=[
                AutonomousStep(specialist=task.specialist, intent=task.intent, actions=task.actions)
                for task in tasks
            ],
        )
        self._remember_routing_inputs(run, intent)
        self.scenario.autonomous_runs[run.id] = run
        self.scenario.touch()
        self.store.save(self.scenario)
        return run

    @staticmethod
    def _remember_routing_inputs(run: AutonomousRun, intent: TurnIntent) -> None:
        """Keep resolved user inputs with pending routing across restarts."""

        for step in run.steps:
            if step.specialist != "route":
                continue
            if intent.route_candidate_id is not None:
                step.route_candidate_id = intent.route_candidate_id
            if intent.route_van_count is not None:
                step.route_van_count = intent.route_van_count
            actions = _action_dependencies(set(step.actions), step.route_candidate_id)
            step.actions = [action for action in _ACTION_ORDER if action in actions]

    def _agent_for(self, specialist: str):
        if specialist == "validation":
            return next((agent for agent in self.master.specialists if agent.name == "validation"), None)
        return next((agent for agent in self.master.specialists if agent.name == specialist), None)

    def _wait_for_job(self, job_id: str) -> object:
        last_update = None
        idle_since = time.monotonic()
        while True:
            job = self.scenario.jobs[job_id]
            if job.status not in {"queued", "running"}:
                return job
            if job.updated_at != last_update:
                last_update = job.updated_at
                idle_since = time.monotonic()
            future = getattr(self.jobs, "_futures", {}).get(job_id)
            if future is not None and future.done():
                job.set_status(
                    "interrupted", message="The worker exited without completing the job.",
                    error="The managed worker ended while the job was still queued or running.",
                )
                self.store.save(self.scenario)
                return job
            if time.monotonic() - idle_since >= self.max_job_idle_seconds:
                try:
                    self.jobs.cancel(self.scenario, job_id)
                except ValueError:
                    if job.status not in {"queued", "running"}:
                        return job
                    raise
                job.message = "Stopped after an hour without reported progress."
                self.store.save(self.scenario)
                return job
            time.sleep(0.1)

    @staticmethod
    def _job_failure_reason(job: object) -> str:
        """Translate retained job diagnostics into a concise progress check."""

        error = str(getattr(job, "error", "") or "")
        kind = str(getattr(job, "kind", "managed") or "managed").replace("_", " ")
        if "Overpass" in error or "road graph" in error.casefold():
            return "The road graph could not be downloaded after all configured map providers were tried."
        if "cancel" in str(getattr(job, "status", "")).casefold():
            if "without reported progress" in str(getattr(job, "message", "")):
                return f"The {kind} job stopped after an hour without reported progress."
            return f"The {kind} job was cancelled."
        if error:
            detail = " ".join(error.split())
            return f"The {kind} job failed: {detail[:240]}{'...' if len(detail) > 240 else ''}"
        return f"The {kind} job failed without a recorded cause."

    def _check_artifacts(self, artifact_ids: list[str]) -> str | None:
        """Return a presentation-safe integrity failure, if one is observed."""

        wanted_city = (self.scenario.request.city or "").casefold()
        wanted_state = (self.scenario.request.state or "").upper()
        for artifact_id in artifact_ids:
            artifact = self.scenario.artifacts.get(artifact_id)
            if artifact is None:
                return "The action reported an output that is not present in the saved scenario."
            for path in artifact.paths.values():
                if path and not Path(path).exists():
                    return "The action recorded an output path that is no longer available."
            # Operations that carry scope must match the active scenario.  The
            # check is deliberately conservative for legacy artifacts without
            # scope metadata, rather than guessing geography from filenames.
            scope_city = str(artifact.summary.get("county") or artifact.summary.get("city") or "").casefold()
            scope_state = str(artifact.summary.get("state") or "").upper()
            if scope_city and wanted_city and scope_city != wanted_city:
                return "The produced artifact belongs to a different city or county than this scenario."
            if scope_state and wanted_state and scope_state != wanted_state:
                return "The produced artifact belongs to a different state than this scenario."
        return None

    def _feasibility_blocker(self, artifact_ids: list[str]) -> str | None:
        """Stop downstream work when a completed operation proves infeasible."""

        for artifact_id in artifact_ids:
            artifact = self.scenario.artifacts.get(artifact_id)
            if artifact is None:
                continue
            status = str(artifact.summary.get("solver_status") or "").strip().upper()
            if status in {"INFEASIBLE", "FAILED", "INVALID"}:
                return f"The {artifact.kind.replace('_', ' ')} output is {status.lower()}, so downstream work cannot continue."
        return None

    @staticmethod
    def _completion_check(step: AutonomousStep, result: AgentResult) -> str:
        """Explain the observed result only after the action has completed."""

        if step.specialist == "results":
            return "The completed scenario evidence is available for the final summary."
        detail = " ".join((result.summary or "").split())
        if len(detail) > 320:
            detail = detail[:317].rstrip() + "..."
        evidence = "The output belongs to the active scenario, so requested downstream work can continue."
        return f"{detail} {evidence}" if detail else evidence

    def _discard_corrupt_outputs(self, artifact_ids: list[str]) -> None:
        """Detach only outputs produced by the failed checked action.

        Files are deliberately retained for diagnosis; removing them here would
        be an unsafe broad cleanup.  Detached artifacts cannot feed a later
        optimizer or route action.
        """

        removed = set(artifact_ids)
        for artifact_id in removed:
            self.scenario.artifacts.pop(artifact_id, None)
        for candidate_id, candidate in list(self.scenario.candidates.items()):
            if candidate.artifact_id in removed or candidate.demand_artifact_id in removed:
                self.scenario.candidates.pop(candidate_id, None)
                if self.scenario.selected_candidate_id == candidate_id:
                    self.scenario.selected_candidate_id = None
        self.scenario.touch()
        self.store.save(self.scenario)

    def _run_step(self, message: str, intent: TurnIntent, run: AutonomousRun, step: AutonomousStep) -> AgentResult:
        specialist_name = step.specialist
        if specialist_name == "route":
            intent = intent.model_copy(update={
                "route_candidate_id": intent.route_candidate_id or step.route_candidate_id,
                "route_van_count": intent.route_van_count or step.route_van_count,
            })
        if specialist_name == "optimize" and "optimize" in step.actions:
            request = self.scenario.request
            missing = []
            if request.mobile_units is None:
                missing.append("number or range of mobile locations to compare")
            if request.site_flexibility is None:
                missing.append("whether to use existing healthcare depots or all eligible sites")
            if request.planning_emphasis is None:
                missing.append("priority: coverage, underserved access, or fewer resources")
            if missing:
                return AgentResult(summary="Population preparation can be used for planning; optimization is waiting for your choices.",
                                   requested_follow_up="Please specify " + "; ".join(missing) + ".")
        if specialist_name == "route" and "route" in step.actions:
            candidate_id = intent.route_candidate_id or self.scenario.selected_candidate_id
            if not intent.model_parsed:
                candidate_id = candidate_id or _routing_candidate(message, self.scenario)
            if not candidate_id:
                return AgentResult(summary="The candidate plans are ready for review.",
                                   requested_follow_up="Which triangle candidate would you like to use, and how many vans are available?")
        agent = self._agent_for(specialist_name)
        if agent is None:
            return AgentResult(summary="No matching Vaxim specialist is available.", blockers=["The planned specialist is unavailable."])
        task = None if specialist_name == "validation" else SpecialistTask(
            specialist=step.specialist, intent=step.intent, actions=step.actions,
        )
        step.status = "running"
        run.touch(); self.store.save(self.scenario)
        context = self._context(message, intent)
        # A geography clarification resumes actions authorized in the saved
        # run.  Their original action list is durable user authorization.
        context.authorizations.update(_action_dependencies(set(step.actions), intent.route_candidate_id))
        result = agent.handle(message, self.scenario, context=context, task=task)
        step.job_ids = list(result.job_ids)
        step.artifact_ids = list(result.artifact_ids)
        for job_id in result.job_ids:
            job = self._wait_for_job(job_id)
            step.artifact_ids.extend(job.artifact_ids)
            if job.status != "succeeded":
                result.blockers.append(self._job_failure_reason(job))
            elif job.message:
                result.summary = job.message
        step.artifact_ids = list(dict.fromkeys(step.artifact_ids))
        return result

    def _next_step(self, step: AutonomousStep | None, reason: str) -> str:
        """Give the user a concrete decision whenever checked work stops."""

        city, state = self.scenario.request.city, self.scenario.request.state
        if not city or not state or "validat" in reason.casefold() and "study location" in reason.casefold():
            return "Which U.S. county or city and state should I use for this study?"
        if "different city or county" in reason.casefold() or "different state" in reason.casefold():
            return f"Please confirm the intended study location: {city}, {state}, or the location recorded in the output?"
        if "infeasible" in reason.casefold():
            return "Which planning constraint may I change, such as the fleet size, eligible sites, or coverage target?"
        if "cancel" in reason.casefold():
            return f"Would you like me to restart the {step.specialist if step else 'requested'} work for {city}, {state}?"
        if step is not None and step.specialist == "data":
            return f"Should I retry population preparation for {city}, {state}, or would you like to change the study location?"
        if step is not None and step.specialist == "route":
            return "Which route input should I revise: the selected plan, van count, or schedule horizon?"
        if step is not None and step.specialist == "abm":
            return "Would you like me to retry the simulation with the saved inputs, or provide a different behavior model?"
        return "Would you like me to retry this action with the saved inputs, or change a specific input?"

    def _geography_clarification(self, message: str, intent: TurnIntent) -> AutonomousRun | None:
        """Find work paused solely for a place clarification in the previous turn."""

        if not (intent.city and intent.state):
            return None
        if intent.model_parsed and (not intent.resume_pending or intent.plan_requested):
            return None
        if not intent.model_parsed and re.search(r"\b(?:create|build|generate|run|optimi[sz]|route|simulat|show|research)\b", message, re.I):
            return None
        previous = next(reversed(list(self.scenario.autonomous_runs.values())), None)
        if previous is None or previous.status != "blocked" or not previous.steps:
            return None
        first = previous.steps[0]
        if first.specialist != "validation" or first.status != "blocked":
            return None
        if not re.search(r"\b(?:county|city|state|location|geograph\w*)\b", first.check, re.I):
            return None
        if not any(step.status == "queued" and step.actions for step in previous.steps[1:]):
            return None
        return previous

    def _completion_next_step(self, run: AutonomousRun) -> str:
        """Name the next user-controlled action after all requested work succeeds."""

        actions = {
            action for step in run.steps if step.status == "succeeded"
            for action in step.actions
        }
        city, state = self.scenario.request.city, self.scenario.request.state
        place = f" for {city}, {state}" if city and state else ""
        if "inspect" in actions:
            return "Tell me which candidate or site you want to compare next, or which result you want explained."
        if "simulate_uptake" in actions:
            return "Ask me to inspect site-level uptake, or tell me which candidate to compare next."
        if "route" in actions:
            return "Ask me to simulate uptake for this route, or tell me which routing input to revise."
        if "select_candidate" in actions:
            return "Tell me the van count and schedule horizon to route the selected candidate."
        if "optimize" in actions or "import_frontier" in actions:
            return "Review the candidate plans and tell me which candidate ID you want to route."
        if "prepare_population" in actions or "prepare_mobility" in actions:
            return (
                "Tell me the number or range of vans to compare (for example, 1–6), whether to keep named "
                "depots fixed or consider all eligible sites, and whether to emphasize coverage, "
                "underserved access, or fewer resources; then I can generate candidate plans."
            )
        if "research" in actions or any(step.specialist == "validation" for step in run.steps):
            return f"Ask me to prepare the synthetic population{place} so we can build candidate plans."
        return "Tell me which Vaxim planning stage you want to run or revise next."

    def _final_summary(self, message: str, run: AutonomousRun, results: list[AgentResult]) -> str:
        if run.status == "complete":
            run.next_step = self._completion_next_step(run)
            if self.final_response is not None:
                try:
                    resolved = self.final_response(message, self.scenario)
                except Exception:
                    # A presentation helper must not discard a completed
                    # workflow or its actionable handoff.
                    resolved = None
                if resolved and not hasattr(self.master.llm, "text"):
                    summary = f"{resolved.rstrip()}\n\nNext step: {run.next_step}"
                    self.scenario.append_history("master", summary)
                    return summary
                if resolved:
                    results = [*results, AgentResult(summary=resolved)]
        if self.master.llm is not None and hasattr(self.master.llm, "text"):
            evidence = AgentResult(summary=(
                f"Workflow state: {run.status}. Reason: {run.terminal_reason}. "
                f"Pending user decision: {run.next_step or 'none'}. "
                f"Checked stages: {[(step.specialist, step.status, step.summary, step.check) for step in run.steps]}. "
                "A pause for missing choices is a normal planning handoff, not a failed workflow. "
                "Answer the user's actual question first. Describe completed work and ask only for missing choices. "
                "Do not repeat generic stop text or attach a canned next-step footer."
            ))
            return self.master.respond(message, self.scenario, [*results, evidence])
        completed = [step.summary for step in run.steps if step.status == "succeeded" and step.summary]
        if run.status == "blocked":
            prefix = " ".join(completed)
            stop = run.terminal_reason
            later = ""
            summary = " ".join(part for part in (prefix, stop, later, run.next_step) if part)
        elif run.status == "deferred":
            summary = " ".join(completed + [run.terminal_reason, run.next_step or "Reply ‘continue’ to resume the saved work."])
        else:
            finished = " ".join(completed) or run.terminal_reason
            summary = f"{finished}\n\nNext step: {run.next_step}"
        self.scenario.append_history("master", summary)
        return summary

    def run(self, message: str) -> str:
        work_message = message
        intent = self.master.extract_turn_intent(message, self.scenario)
        latest = next(reversed(list(self.scenario.autonomous_runs.values())), None)
        # Successful model decisions own continuation too. Literal recovery
        # is reserved for an unavailable provider or an offline terminal.
        previous = (latest if latest is not None and latest.status == "deferred"
                    and (intent.resume_pending or (not intent.model_parsed and message.strip().casefold() == "continue"))
                    else None)
        if intent._provider_failed and not intent.tasks:
            self.scenario.append_history("user", message)
            response = (
                "The AI planning service is temporarily unavailable, so I couldn't reliably interpret that request. "
                "Your saved plan is intact and no new work was started. Please try again shortly."
            )
            self.scenario.append_history("master", response)
            self.store.save(self.scenario)
            return response
        geography_run = None if previous is not None else self._geography_clarification(message, intent)
        self.master.record_user_facts(work_message, self.scenario, intent=intent)
        self.scenario.append_history("user", message)
        deferred = [step for step in previous.steps if step.status in {"queued", "deferred"}] if previous else None
        if geography_run is not None:
            deferred = [step for step in geography_run.steps if step.status in {"blocked", "queued"}]
        elif (intent.resume_pending or (intent.turn_kind != "conversation" and any(
                getattr(intent, field) is not None for field in
                ("minimum_mobile_units", "mobile_units", "site_flexibility", "planning_emphasis", "planning_horizon_days",
                 "route_candidate_id", "route_van_count")
        ))) and latest is not None and latest.status in {"blocked", "deferred"} and not intent.plan_requested:
            deferred = [step for step in latest.steps if step.status in {"blocked", "queued", "deferred"}]
        if intent.model_parsed and intent.turn_kind == "conversation":
            evidence = self.final_response(message, self.scenario) if self.final_response else None
            response = self.master.respond(message, self.scenario, [AgentResult(summary=evidence)] if evidence else [])
            self.store.save(self.scenario)
            return response
        run = self._plan(message, intent, deferred=deferred)
        if not run.steps:
            # No tool call is a normal conversational turn, not an execution failure.
            self.scenario.autonomous_runs.pop(run.id)
            evidence = self.final_response(message, self.scenario) if self.final_response else None
            response = self.master.respond(message, self.scenario, [AgentResult(summary=evidence)] if evidence else [])
            self.store.save(self.scenario)
            return response

        if intent.plan_summary:
            self._note(intent.plan_summary)

        results: list[AgentResult] = []
        pending = list(run.steps)
        while pending:
            step = pending.pop(0)
            if run.cycles_used >= run.max_cycles:
                step.status = "deferred"
                for remaining in pending:
                    remaining.status = "deferred"
                run.status, run.terminal_reason = "deferred", "The five action-and-check cycle limit was reached."
                run.next_step = "Would you like me to continue the saved work? Reply ‘continue’ to resume."
                self._note("I reached this prompt’s five checked actions, so I saved the remaining work for a later “continue” request.")
                break
            run.cycles_used += 1
            try:
                result = self._run_step(work_message, intent, run, step)
            except Exception as exc:
                for job_id in step.job_ids:
                    job = self.scenario.jobs.get(job_id)
                    if job is not None and job.status in {"queued", "running"} and self.jobs is not None:
                        try:
                            self.jobs.cancel(self.scenario, job_id)
                        except ValueError:
                            pass
                step.status = "blocked"
                step.check = "An unexpected specialist error interrupted this action."
                run.status, run.terminal_reason = "blocked", step.check
                run.next_step = self._next_step(step, step.check)
                self._note(f"The {step.specialist} action stopped: {step.check} {run.next_step}")
                self.scenario.add_artifact(Artifact(
                    kind="tool_error", producer=step.specialist,
                    summary={"error_code": "unexpected_supervisor_error", "diagnostic": f"{type(exc).__name__}: {exc}"},
                ))
                break
            results.append(result)
            corruption = self._check_artifacts(step.artifact_ids)
            if corruption:
                if step.retry_count == 0 and run.cycles_used < run.max_cycles:
                    step.retry_count += 1
                    step.status, step.check = "queued", corruption
                    self._discard_corrupt_outputs(step.artifact_ids)
                    self._note(
                        f"The {step.specialist} action finished, but its output was corrupted or geographically inconsistent. "
                        f"I removed it from this scenario and am retrying once with the saved canonical geography."
                    )
                    pending.insert(0, step)
                    continue
                step.status, step.check = "corrupt", corruption
                run.status, run.terminal_reason = "blocked", corruption
                run.next_step = self._next_step(step, corruption)
                self._note(f"The {step.specialist} action finished, but I stopped before downstream work because {corruption.lower()} {run.next_step}")
                break
            infeasible = self._feasibility_blocker(step.artifact_ids)
            if infeasible:
                step.status, step.check = "blocked", infeasible
                run.status, run.terminal_reason = "blocked", infeasible
                run.next_step = self._next_step(step, infeasible)
                self._note(f"The {step.specialist} action finished, but I stopped before downstream work because {infeasible.lower()} {run.next_step}")
                break
            if result.blockers or result.requested_follow_up:
                step.status = "blocked"
                step.check = result.blockers[0] if result.blockers else result.summary
                run.status, run.terminal_reason = "blocked", step.check
                run.next_step = result.requested_follow_up or self._next_step(step, step.check)
                self._note(f"The {step.specialist} action did not complete: {step.check} {run.next_step}")
                break
            step.status, step.summary = "succeeded", result.summary
            step.check = self._completion_check(step, result)
            self._note(f"The {step.specialist} action finished. {step.check}")
            run.touch(); self.store.save(self.scenario)
        if not pending and run.status == "running":
            run.status, run.terminal_reason = "complete", "All planned actions completed their checks."

        if run.status == "running":
            run.status, run.terminal_reason = "complete", "All planned actions completed their checks."
        run.final_summary = self._final_summary(message, run, results)
        run.touch(); self.store.save(self.scenario)
        return run.final_summary
