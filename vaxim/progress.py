"""Optional structured presentation reporting for long-running Vaxim work.

The context is empty for the established CLI, so existing terminal output is
preserved. The browser job runner installs a reporter in its worker thread and
the same helpers become clean UI events instead of extra terminal lines.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Iterator


ProgressSink = Callable[[str, int | None, int | None], None]
_sink: ContextVar[ProgressSink | None] = ContextVar("vaxim_progress_sink", default=None)


@contextmanager
def reporting_to(sink: ProgressSink | None) -> Iterator[None]:
    token = _sink.set(sink)
    try:
        yield
    finally:
        _sink.reset(token)


def report_progress(label: str, current: int, total: int | None) -> bool:
    sink = _sink.get()
    if sink is None:
        return False
    sink(_clean(label), current, total)
    return True


def report_status(label: str) -> bool:
    sink = _sink.get()
    if sink is None:
        return False
    sink(_clean(label), None, None)
    return True


def _clean(label: str) -> str:
    return " ".join(str(label).strip().rstrip(".").split())
