"""Small filesystem-backed persistence for resumable interactive workflows."""

from __future__ import annotations

from pathlib import Path

from .workflow_models import WorkflowRun


class WorkflowRunStore:
    """Persist each run independently so a later chat turn can resume it."""

    def __init__(self, directory: str | Path = ".vaxim/runs") -> None:
        self.directory = Path(directory)

    def save(self, run: WorkflowRun) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{run.run_id}.json"
        path.write_text(run.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load(self, run_id: str) -> WorkflowRun:
        path = self.directory / f"{run_id}.json"
        if not path.is_file():
            raise FileNotFoundError(f"No saved Vaxim workflow run exists for {run_id!r}.")
        return WorkflowRun.model_validate_json(path.read_text(encoding="utf-8"))
