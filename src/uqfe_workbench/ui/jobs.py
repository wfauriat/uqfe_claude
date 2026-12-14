"""Qt glue for background work (frozen API, WP5).

- ``run_in_thread``: run a plain-Python services call in a QThreadPool; deliver result / error /
  progress through Qt signals on the GUI thread.
- ``RunnerBridge``: polls ``services.runners.RunnerPool.poll()`` with a QTimer and re-emits events
  as signals (job_status(JobInfo), job_progress(str, dict), log_record(dict),
  job_result(str, object), job_error(str, str)); ``jobs_changed(list)`` carries the job table.
"""

from __future__ import annotations

import inspect
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Signal, Slot

_ACTIVE: set[_Task] = set()


def call_flex(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call ``fn`` passing only the keyword arguments its signature accepts."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args, **kwargs)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in sig.parameters})


def set_thread_cap(n: int, pool: QThreadPool | None = None) -> None:
    """Cap the in-process thread pool used by :func:`run_in_thread`."""
    (pool or QThreadPool.globalInstance()).setMaxThreadCount(max(1, int(n)))


class _Signals(QObject):
    result = Signal(object)
    error = Signal(str)
    progress = Signal(object)
    finished = Signal()

    def __init__(self, on_result, on_error, on_progress) -> None:
        super().__init__()
        self._cb = (on_result, on_error, on_progress)
        # Slots of this (GUI-thread) object: delivery is queued onto the GUI thread.
        self.result.connect(self._on_result)
        self.error.connect(self._on_error)
        self.progress.connect(self._on_progress)

    @Slot(object)
    def _on_result(self, value: object) -> None:
        self._call(0, value)

    @Slot(str)
    def _on_error(self, tb: str) -> None:
        self._call(1, tb)

    @Slot(object)
    def _on_progress(self, info: object) -> None:
        self._call(2, info)

    def _call(self, i: int, arg: object) -> None:
        """Run callback ``i``; a callback whose widget was deleted meanwhile is dropped."""
        if self._cb[i]:
            try:
                self._cb[i](arg)
            except RuntimeError as e:
                if "already deleted" not in str(e):
                    raise


class _Task(QRunnable):
    def __init__(self, fn, args, kwargs, signals: _Signals, with_progress: bool) -> None:
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals, self.with_progress = signals, with_progress
        self.setAutoDelete(False)

    def run(self) -> None:
        try:
            kw = dict(self.kwargs)
            if self.with_progress:
                kw["progress"] = self.signals.progress.emit
            out = self.fn(*self.args, **kw)
        except BaseException:  # noqa: BLE001 - every error becomes data (traceback text)
            self.signals.error.emit(traceback.format_exc())
        else:
            self.signals.result.emit(out)
        finally:
            self.signals.finished.emit()


def run_in_thread(
    fn: Callable[..., Any],
    *args: Any,
    on_result: Callable[[Any], None] | None = None,
    on_error: Callable[[str], None] | None = None,
    on_progress: Callable[[Any], None] | None = None,
    pool: QThreadPool | None = None,
    **kwargs: Any,
) -> None:
    """Run ``fn(*args, **kwargs)`` on a QThreadPool; callbacks run on the GUI thread.

    If ``on_progress`` is given, ``fn`` receives a ``progress=<callable(obj)>`` keyword.
    """
    sig = _Signals(on_result, on_error, on_progress)
    task = _Task(fn, args, kwargs, sig, on_progress is not None)
    _ACTIVE.add(task)

    def _release() -> None:
        # Deferred so queued result / error signals are delivered before release.
        QTimer.singleShot(0, lambda: _ACTIVE.discard(task))

    sig.finished.connect(_release)
    (pool or QThreadPool.globalInstance()).start(task)


class RunnerBridge(QObject):
    """Poll a ``RunnerPool`` and re-emit its events as Qt signals.

    ``pool`` is a RunnerPool or a zero-argument factory creating it lazily (first use of
    :attr:`pool`), so that no worker processes exist until a job is submitted.
    """

    job_status = Signal(object)  # JobInfo
    job_progress = Signal(str, object)
    log_record = Signal(object)
    job_result = Signal(str, object)
    job_error = Signal(str, str)
    jobs_changed = Signal(object)  # list[JobInfo], emitted every tick while a pool exists

    def __init__(self, pool: Any = None, interval_ms: int = 200, parent: QObject | None = None):
        super().__init__(parent)
        self._pool = None if callable(pool) and not hasattr(pool, "poll") else pool
        self._factory = pool if self._pool is None and callable(pool) else None
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self.tick)
        self._timer.start()

    @property
    def pool(self) -> Any:
        if self._pool is None:
            if self._factory is None:
                raise RuntimeError("RunnerBridge has no pool or pool factory")
            self._pool = self._factory()
        return self._pool

    @property
    def has_pool(self) -> bool:
        return self._pool is not None

    def set_pool(self, pool: Any) -> None:
        self._pool = pool

    @Slot()
    def tick(self) -> None:
        if self._pool is None:
            return
        try:
            events = self._pool.poll()
            jobs = self._pool.jobs()
        except Exception:  # noqa: BLE001 - telemetry of the pool must never kill the GUI
            self.log_record.emit(
                {"level": "ERROR", "name": "ui.jobs", "msg": traceback.format_exc(), "pid": 0}
            )
            return
        for ev in events:
            if ev.kind == "status":
                self.job_status.emit(ev.payload)
            elif ev.kind == "progress":
                self.job_progress.emit(ev.job_id, ev.payload)
            elif ev.kind == "log":
                self.log_record.emit(ev.payload)
            elif ev.kind == "result":
                self.job_result.emit(ev.job_id, ev.payload)
            elif ev.kind == "error":
                self.job_error.emit(ev.job_id, str(ev.payload))
        self.jobs_changed.emit(jobs)

    def stop(self) -> None:
        self._timer.stop()


def default_services() -> Any:
    """Lazily import the services modules used by the Case / Results tabs (a namespace)."""
    import importlib
    from types import SimpleNamespace

    def _imp(name: str) -> Any:
        try:
            return importlib.import_module(f"uqfe_workbench.services.{name}")
        except ImportError:
            return None

    return SimpleNamespace(
        case=_imp("case"),
        results=_imp("results"),
        fields=_imp("plotting.fields"),
        forces=_imp("plotting.forces"),
        logbus=_imp("logbus"),
    )


def first_attr(obj: Any, names: tuple[str, ...], default: Any = None) -> Any:
    """First existing, non-None attribute (or mapping key) among ``names``."""
    for n in names:
        v = obj.get(n) if isinstance(obj, dict) else getattr(obj, n, None)
        if v is not None:
            return v
    return default
