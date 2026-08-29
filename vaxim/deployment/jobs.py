"""Small managed-job runner for explicitly requested terminal work."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import inspect
from threading import Lock
from typing import Callable

from vaxim.progress import reporting_to
from .scenario import JobRecord, Scenario, ScenarioStore


class JobCancelled(RuntimeError):
    """Internal signal used by cooperative multi-stage jobs."""


class ManagedJobRunner:
    """Run one user-authorized write job at a time for each scenario.

    Threaded execution keeps existing Python APIs usable on Windows.  Running
    work is deliberately not resumed after a process restart; ``ScenarioStore``
    marks it interrupted so the user has to resubmit it.
    """

    def __init__(
        self,
        store: ScenarioStore,
        *,
        max_workers: int = 2,
        event_sink: Callable[[str, int | None, int | None], None] | None = None,
    ) -> None:
        self.store = store
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="vaxim-job")
        self._lock = Lock()
        self._futures: dict[str, Future[object]] = {}
        self.event_sink = event_sink

    def submit(self, scenario: Scenario, kind: str, work: Callable[..., tuple[list[str], str]]) -> JobRecord:
        job = scenario.add_job(JobRecord(kind=kind))
        self.store.save(scenario)

        def run() -> object:
            def ensure_not_cancelled() -> None:
                """Stop cooperative work before it publishes another stage."""
                with self._lock:
                    if job.status == "cancelled":
                        raise JobCancelled()

            def report(label: str, current: int | None, total: int | None) -> None:
                # ``report_progress`` is used inside download and generation
                # loops, bypassing the coarse ``progress`` callback below.
                # It is therefore also the frequent cancellation checkpoint.
                ensure_not_cancelled()
                if self.event_sink is not None:
                    self.event_sink(label, current, total)

            with self._lock:
                if job.status == "cancelled":
                    self.store.save(scenario)
                    return None
                job.set_status("running", message="Running")
                self.store.save(scenario)

            def progress(message: str) -> None:
                ensure_not_cancelled()
                with self._lock:
                    job.set_status("running", message=message)
                    self.store.save(scenario)
                report(message, None, None)
            try:
                with reporting_to(report):
                    ensure_not_cancelled()
                    artifact_ids, message = work(progress) if inspect.signature(work).parameters else work()
            except JobCancelled:
                with self._lock:
                    self.store.save(scenario)
                return None
            except Exception as exc:
                with self._lock:
                    if job.status == "cancelled":
                        # A request that was already in flight may fail while
                        # cancellation is propagating.  Preserve the user's
                        # cancellation rather than overwriting it as a failure.
                        self.store.save(scenario)
                        return None
                    job.set_status("failed", message="Failed", error=f"{type(exc).__name__}: {exc}")
                    self.store.save(scenario)
                return None
            with self._lock:
                if job.status == "cancelled":
                    # Some legacy services cannot be forcibly stopped mid-call;
                    # never publish their completion after a user cancellation.
                    self.store.save(scenario)
                    return None
                job.artifact_ids = artifact_ids
                job.set_status("succeeded", message=message)
                self.store.save(scenario)
            return None

        self._futures[job.id] = self.executor.submit(run)
        return job

    def cancel(self, scenario: Scenario, job_id: str) -> JobRecord:
        """Cancel a queued job or discard a running job's eventual result."""

        try:
            job = scenario.jobs[job_id]
        except KeyError as exc:
            raise ValueError(f"Unknown job {job_id!r}") from exc
        if job.status not in {"queued", "running"}:
            raise ValueError(f"Job {job_id} is already {job.status}")
        future = self._futures.get(job_id)
        if future is not None:
            future.cancel()
        job.set_status("cancelled", message="Cancelled by user; any in-flight result will be discarded.")
        self.store.save(scenario)
        return job
