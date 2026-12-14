"""Runner pool for solver jobs (single runs and campaigns): INTERFACE STUB (frozen API, WP5).

Pure Python, no Qt. Worker processes run with 1 BLAS/OpenMP thread each. The UI polls
:meth:`RunnerPool.poll` from a QTimer; nothing here blocks the caller.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

JobKind = Literal["single", "campaign"]
JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]


@dataclass
class WorkerInfo:
    pid: int
    cpu_percent: float  # sampled from /proc, no extra dependency
    rss_mb: float
    current: str | None = None  # config hash / run label being computed


@dataclass
class JobInfo:
    job_id: str
    kind: JobKind
    name: str
    status: JobStatus
    progress: float = 0.0  # 0..1
    n_done: int = 0
    n_total: int = 0
    n_failed: int = 0  # non-OK statuses (failures are data)
    elapsed: float = 0.0
    eta: float | None = None
    message: str = ""
    workers: list[WorkerInfo] = field(default_factory=list)


@dataclass
class Event:
    """Non-blocking notification drained by :meth:`RunnerPool.poll`.

    kind: "status" (JobInfo changed), "progress" (payload: dict, e.g. {"t": .., "C_L": ..} for an
    unsteady single run, or {"n_done": .., "n_total": ..}), "log" (payload: logging-style dict
    {"level", "name", "msg", "pid"}), "result" (payload: run record id / dataset path), "error"
    (payload: traceback text).
    """

    job_id: str
    kind: Literal["status", "progress", "log", "result", "error"]
    payload: Any = None


class RunnerPool:
    def __init__(self, n_runners: int) -> None:
        raise NotImplementedError

    @property
    def n_runners(self) -> int: ...

    def set_n_runners(self, n: int) -> None:
        """Change the number of worker processes; applied at the next scheduling point (the pool is
        drained and re-created; completed runs are never lost)."""
        raise NotImplementedError

    def submit_single(
        self,
        params: dict[str, float],
        level: int,
        mode: str,
        extra: dict[str, Any] | None = None,
        name: str = "",
    ) -> str:
        """Run one case (``ufe_uq.CylinderModel``) in a worker; returns job_id."""
        raise NotImplementedError

    def submit_campaign(
        self,
        params_list: list[dict[str, float]],
        level: int,
        mode: str,
        directory: str,
        extra: dict[str, Any] | None = None,
        name: str = "",
    ) -> str:
        """Run a design through a resumable ``uqkit.study.Study`` in ``directory``."""
        raise NotImplementedError

    def cancel(self, job_id: str) -> None:
        raise NotImplementedError

    def jobs(self) -> list[JobInfo]:
        raise NotImplementedError

    def poll(self) -> list[Event]:
        """Drain pending events (never blocks)."""
        raise NotImplementedError

    def result(self, job_id: str) -> Any:
        """Single job: a ``services.case.RunRecord``; campaign: a ``uqkit.data.Dataset``."""
        raise NotImplementedError

    def shutdown(self, wait: bool = False) -> None:
        raise NotImplementedError
