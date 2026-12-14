"""Runner pool for solver jobs (single runs and campaigns). Pure Python, no Qt.

Frozen public API (WP5): ``RunnerPool``, ``JobInfo``, ``WorkerInfo``, ``Event``. Additions are
backwards compatible (``RunnerPool.workers``, ``default_n_runners``, ``estimate_max_runners``).

Design: a scheduler thread in the caller's process owns a set of worker *processes*
(forkserver, else spawn; 1 BLAS/OpenMP thread each; each has a duplex pipe). Workers execute one
task at a time and report ``start / progress / log / done / error`` messages; the scheduler turns
them into :class:`Event` objects in a thread-safe queue drained by :meth:`RunnerPool.poll` (which
never blocks). Campaign runs are stored in ``<directory>/runs`` with ``uqkit.study.Study``
semantics (keyed by config hash, atomic, resumable: existing runs are skipped), so completed runs
survive cancel, a crashed worker or a change of the runner count.

* ``set_n_runners(n)``: applied at the next scheduling point (within ~0.1 s); extra workers retire
  after their current run (never killed), missing ones are started on demand.
* ``cancel(job_id)``: pending tasks are dropped and workers busy with the job are terminated
  (a solver run cannot be interrupted cooperatively), so cancel takes effect within ~1 s.
* Worker statistics (pid, CPU %, RSS) are sampled from ``/proc`` (no psutil).
"""

from __future__ import annotations

import logging
import multiprocessing as mp
import multiprocessing.connection as mpc
import os
import queue
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from uqfe_workbench.services.logbus import QueueLogHandler, get_logbus

JobKind = Literal["single", "campaign"]
JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
_log = logging.getLogger("uqfe_workbench.runners")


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


# --------------------------------------------------------------------------------------------
# system helpers (/proc)
# --------------------------------------------------------------------------------------------
def physical_cores() -> int:
    """Physical core count from /proc/cpuinfo (falls back to half the logical cores)."""
    try:
        pairs, phys, core = set(), None, None
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("physical id"):
                phys = line.split(":")[1].strip()
            elif line.startswith("core id"):
                core = line.split(":")[1].strip()
            elif not line.strip():
                if core is not None:
                    pairs.add((phys, core))
                phys = core = None
        if core is not None:
            pairs.add((phys, core))
        if pairs:
            return len(pairs)
    except OSError:
        pass
    return max(1, (os.cpu_count() or 2) // 2)


def default_n_runners() -> int:
    """Default runner count: min(8, physical_cores // 2), at least 1."""
    return max(1, min(8, physical_cores() // 2))


def mem_available_mb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("inf")


def estimate_max_runners(rss_per_worker_mb: float) -> int:
    """Largest worker count whose total RSS stays below 70 % of MemAvailable (at least 1)."""
    if rss_per_worker_mb <= 0:
        return max(1, os.cpu_count() or 1)
    return max(1, int(0.7 * mem_available_mb() // rss_per_worker_mb))


def memory_warning(n_runners: int, rss_per_worker_mb: float) -> str | None:
    """Warning text if ``n_runners x rss`` exceeds 70 % of available memory, else None."""
    need, avail = n_runners * rss_per_worker_mb, mem_available_mb()
    if need > 0.7 * avail:
        return (
            f"{n_runners} runners x {rss_per_worker_mb:.0f} MB = {need:.0f} MB exceeds 70 % of "
            f"available memory ({avail:.0f} MB); at most {estimate_max_runners(rss_per_worker_mb)}"
            " runners are advisable"
        )
    return None


_CLK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def proc_sample(pid: int) -> tuple[float, float] | None:
    """(cumulative CPU seconds, RSS in MB) of a process from /proc, or None if gone."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        rest = stat.rsplit(")", 1)[1].split()
        cpu = (int(rest[11]) + int(rest[12])) / _CLK
        rss = 0.0
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = float(line.split()[1]) / 1024.0
                break
        return cpu, rss
    except (OSError, IndexError, ValueError):
        return None


# --------------------------------------------------------------------------------------------
# worker process
# --------------------------------------------------------------------------------------------
def _worker_main(conn: Any) -> None:
    """Worker loop: receive ``(task_id, kind, args)``; ``None`` = retire."""
    for v in _THREAD_VARS:
        os.environ[v] = "1"
    root = logging.getLogger("uqfe_workbench")
    root.setLevel(logging.INFO)
    root.addHandler(QueueLogHandler(lambda d: conn.send(("log", d))))
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        tid, kind, args = msg
        conn.send(("start", tid))
        try:
            if kind == "single":
                from uqfe_workbench.services.case import run_case

                params, level, mode, extra = args
                rec = run_case(
                    params,
                    level,
                    mode,
                    extra,
                    progress=lambda d, tid=tid: conn.send(("progress", tid, d)),
                )
                conn.send(("done", tid, rec))
            elif kind == "run":
                from ufe.dfg.case import DFGConfig
                from ufe_uq.model import CylinderModel
                from uqkit.study import _execute

                params, level, mode, extra = args
                model = CylinderModel(level=level, mode=mode, base=DFGConfig(extra=dict(extra)))
                conn.send(("done", tid, _execute(model, params, None)))
            else:
                raise ValueError(f"unknown task kind {kind!r}")
        except BaseException:  # noqa: BLE001
            conn.send(("error", tid, traceback.format_exc()))


# --------------------------------------------------------------------------------------------
# pool
# --------------------------------------------------------------------------------------------
@dataclass
class _Task:
    tid: str
    job_id: str
    kind: str  # "single" | "run"
    args: tuple
    label: str
    run_hash: str = ""


class _Worker:
    def __init__(self, proc: Any, conn: Any) -> None:
        self.proc, self.conn = proc, conn
        self.pid: int = proc.pid
        self.task: _Task | None = None
        self.retiring = False
        self.killed = False
        self.cpu_percent = 0.0
        self.rss_mb = 0.0
        self._last: tuple[float, float] | None = None  # (wall, cpu seconds)

    def sample(self) -> None:
        s = proc_sample(self.pid)
        if s is None:
            return
        now = time.monotonic()
        if self._last is not None and now > self._last[0]:
            self.cpu_percent = max(0.0, 100.0 * (s[0] - self._last[1]) / (now - self._last[0]))
        self._last = (now, s[0])
        self.rss_mb = s[1]


class _Job:
    def __init__(self, info: JobInfo) -> None:
        self.info = info
        self.t0 = time.monotonic()
        self.cancelled = False
        self.n_pending = 0  # tasks not yet finished (queued or running)
        self.n_new_done = 0
        self.study: Any = None
        self.X: Any = None
        self.result: Any = None
        self.directory: str = ""
        self.t_end = 0.0  # single unsteady: for the progress fraction


class RunnerPool:
    def __init__(self, n_runners: int) -> None:
        self._target = max(1, int(n_runners))
        methods = mp.get_all_start_methods()
        self._ctx = mp.get_context("forkserver" if "forkserver" in methods else "spawn")
        self._events: queue.Queue[Event] = queue.Queue()
        self._lock = threading.RLock()
        self._workers: list[_Worker] = []
        self._tasks: deque[_Task] = deque()
        self._jobs: dict[str, _Job] = {}
        self._counter = 0
        self._stop = False
        self._thread: threading.Thread | None = None
        self._last_stats = 0.0
        get_logbus()

    # -- configuration ---------------------------------------------------------------------
    @property
    def n_runners(self) -> int:
        return self._target

    def set_n_runners(self, n: int) -> None:
        """Change the number of worker processes; applied at the next scheduling point (extra
        workers retire after their current run, new ones start on demand; completed runs are
        stored on disk as they finish and are never lost)."""
        with self._lock:
            self._target = max(1, int(n))
        _log.info("runner count set to %d", self._target)

    # -- submission ------------------------------------------------------------------------
    def _new_job(self, kind: JobKind, name: str, n_total: int) -> _Job:
        with self._lock:
            self._counter += 1
            jid = f"{'S' if kind == 'single' else 'C'}{self._counter:03d}"
            job = _Job(JobInfo(jid, kind, name or jid, "queued", n_total=n_total))
            self._jobs[jid] = job
            return job

    def submit_single(
        self,
        params: dict[str, float],
        level: int,
        mode: str,
        extra: dict[str, Any] | None = None,
        name: str = "",
    ) -> str:
        """Run one case (``ufe_uq.CylinderModel``) in a worker; returns job_id."""
        job = self._new_job("single", name or f"single run ({mode}, level {level})", 1)
        job.t_end = float(params.get("t_end", 0.0) or 0.0)
        task = _Task(
            f"{job.info.job_id}:0", job.info.job_id, "single",
            ({k: float(v) for k, v in params.items()}, int(level), mode, dict(extra or {})),
            name or "single",
        )  # fmt: skip
        with self._lock:
            job.n_pending = 1
            self._tasks.append(task)
        _log.info("job %s submitted: single %s run, level %d", job.info.job_id, mode, level)
        self._emit_status(job)
        self._ensure_thread()
        return job.info.job_id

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
        import numpy as np

        from ufe.dfg.case import DFGConfig
        from ufe_uq.model import CylinderModel
        from uqfe_workbench.services.case import campaign_model_id
        from uqkit.space import Parameter, ParameterSpace, Uniform
        from uqkit.study import Study

        extra = dict(extra or {})
        names = list(params_list[0]) if params_list else []
        X = np.array([[float(p[n]) for n in names] for p in params_list]).reshape(
            len(params_list), len(names)
        )
        space = ParameterSpace([Parameter(n, Uniform(-1e9, 1e9)) for n in names])
        model = CylinderModel(level=level, mode=mode, base=DFGConfig(extra=extra))
        study = Study(model, space, directory, model_id=campaign_model_id(mode, level, extra))
        dicts = space.as_dicts(X)
        hashes = [study.run_hash(p) for p in dicts]
        uniq: dict[str, dict[str, float]] = dict(zip(hashes, dicts, strict=True))
        job = self._new_job("campaign", name or f"campaign ({len(uniq)} runs)", len(uniq))
        job.study, job.X, job.directory = study, X, str(directory)
        todo = [(h, p) for h, p in uniq.items() if not study._exists(h)]
        n_failed = 0
        for h in uniq:
            if study._exists(h):
                with np.load(study._paths(h)[0]) as z:
                    n_failed += int(int(z["status"]) != 0)
        job.info.n_done = len(uniq) - len(todo)
        job.info.n_failed = n_failed
        job.n_pending = len(todo)
        with self._lock:
            for i, (h, p) in enumerate(todo):
                self._tasks.append(
                    _Task(
                        f"{job.info.job_id}:{i}",
                        job.info.job_id,
                        "run",
                        (p, int(level), mode, extra),
                        h,
                        h,
                    )  # fmt: skip
                )
        _log.info(
            "job %s submitted: campaign of %d runs (%d cached) in %s",
            job.info.job_id, len(uniq), len(uniq) - len(todo), directory,
        )  # fmt: skip
        if not todo:
            self._finish(job, "done")
        else:
            self._emit_status(job)
        self._ensure_thread()
        return job.info.job_id

    # -- control ---------------------------------------------------------------------------
    def cancel(self, job_id: str) -> None:
        """Drop the job's pending runs and terminate workers busy with it (completed runs stay)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.info.status in ("done", "failed", "cancelled"):
                return
            job.cancelled = True
            self._tasks = deque(t for t in self._tasks if t.job_id != job_id)
            for w in self._workers:
                if w.task is not None and w.task.job_id == job_id and not w.killed:
                    w.killed = True
                    w.task = None
                    try:
                        w.proc.terminate()
                    except Exception:  # noqa: BLE001
                        pass
            job.n_pending = 0
        _log.info("job %s cancelled", job_id)
        self._finish(job, "cancelled")

    def jobs(self) -> list[JobInfo]:
        with self._lock:
            return [self._snapshot(j) for j in self._jobs.values()]

    def workers(self) -> list[WorkerInfo]:
        """All live workers (including idle ones)."""
        with self._lock:
            return [self._winfo(w) for w in self._workers if not w.killed]

    def poll(self) -> list[Event]:
        """Drain pending events (never blocks)."""
        out: list[Event] = []
        while True:
            try:
                out.append(self._events.get_nowait())
            except queue.Empty:
                return out

    def result(self, job_id: str) -> Any:
        """Single job: a ``services.case.RunRecord``; campaign: a ``uqkit.data.Dataset`` (of the
        completed runs, in design order). None while a single job has no result yet."""
        with self._lock:
            job = self._jobs[job_id]
        if job.info.kind == "single":
            return job.result
        return job.study.run(job.X, n_workers=1, progress=False, should_stop=lambda: True)

    def shutdown(self, wait: bool = False) -> None:
        """Stop the pool. ``wait=True`` lets running jobs finish first; otherwise workers are
        terminated (completed runs are already on disk)."""
        if wait:
            while True:
                with self._lock:
                    busy = any(j.info.status in ("queued", "running") for j in self._jobs.values())
                if not busy:
                    break
                time.sleep(0.05)
        else:
            for jid in [j for j, x in list(self._jobs.items()) if x.info.status == "running"]:
                self.cancel(jid)
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        with self._lock:
            workers, self._workers = self._workers, []
        for w in workers:
            self._kill(w)

    # -- internals -------------------------------------------------------------------------
    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._stop = False
                self._thread = threading.Thread(
                    target=self._loop, name="uqfe-runner-scheduler", daemon=True
                )
                self._thread.start()

    def _winfo(self, w: _Worker) -> WorkerInfo:
        return WorkerInfo(w.pid, w.cpu_percent, w.rss_mb, w.task.label if w.task else None)

    def _snapshot(self, job: _Job) -> JobInfo:
        i = job.info
        if i.status in ("queued", "running"):
            i.elapsed = time.monotonic() - job.t0
            if job.n_new_done > 0 and i.n_total > i.n_done:
                i.eta = i.elapsed / job.n_new_done * (i.n_total - i.n_done)
            elif i.status == "running" and job.info.kind == "single" and i.progress > 0.02:
                i.eta = i.elapsed * (1.0 - i.progress) / i.progress
        else:
            i.eta = None
        if i.n_total:
            i.progress = (
                max(i.progress, i.n_done / i.n_total) if i.kind == "campaign" else i.progress
            )
        ws = [self._winfo(w) for w in self._workers if w.task and w.task.job_id == i.job_id]
        return JobInfo(**{**i.__dict__, "workers": ws})

    def _emit_status(self, job: _Job) -> None:
        with self._lock:
            snap = self._snapshot(job)
        self._events.put(Event(job.info.job_id, "status", snap))

    def _finish(self, job: _Job, status: JobStatus, message: str = "") -> None:
        with self._lock:
            if job.info.status in ("done", "failed", "cancelled"):
                return
            job.info.status = status
            job.info.message = message or job.info.message
            if status == "done":
                job.info.progress = 1.0
            job.info.elapsed = time.monotonic() - job.t0
        self._emit_status(job)
        if status == "done":
            if job.info.kind == "campaign":
                self._events.put(Event(job.info.job_id, "result", job.directory))
            elif job.result is not None:
                self._events.put(Event(job.info.job_id, "result", job.result.run_id))
        _log.info("job %s %s (%d/%d runs)", job.info.job_id, status, job.info.n_done,
                  job.info.n_total)  # fmt: skip

    def _spawn(self) -> _Worker:
        saved = {v: os.environ.get(v) for v in _THREAD_VARS}
        for v in _THREAD_VARS:
            os.environ[v] = "1"
        try:
            parent, child = self._ctx.Pipe(duplex=True)
            proc = self._ctx.Process(target=_worker_main, args=(child,), daemon=True)
            proc.start()
            child.close()
        finally:
            for v, s in saved.items():
                if s is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = s
        return _Worker(proc, parent)

    @staticmethod
    def _kill(w: _Worker) -> None:
        try:
            if w.proc.is_alive():
                w.proc.terminate()
            w.proc.join(timeout=1.0)
            if w.proc.is_alive():
                w.proc.kill()
                w.proc.join(timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            w.conn.close()
        except Exception:  # noqa: BLE001
            pass

    def _reconcile(self) -> None:
        """Scheduling point: adjust the worker set to the target and hand out tasks."""
        with self._lock:
            self._workers = [w for w in self._workers if not w.killed or w.proc.is_alive()]
            live = [w for w in self._workers if not w.killed and not w.retiring]
            busy = sum(1 for w in live if w.task is not None)
            if len(live) > self._target:  # retire surplus: idle first, busy after their run
                surplus = sorted(live, key=lambda w: w.task is not None)[: len(live) - self._target]
                for w in surplus:
                    w.retiring = True
                    if w.task is None:
                        try:
                            w.conn.send(None)
                        except (OSError, BrokenPipeError):
                            pass
                live = [w for w in live if not w.retiring]
            need = min(self._target, busy + len(self._tasks)) - len(live)
            for _ in range(max(0, need)):
                w = self._spawn()
                self._workers.append(w)
                live.append(w)
                _log.info("worker %d started (%d runners)", w.pid, len(live))
            for w in live:
                if w.task is None and self._tasks:
                    t = self._tasks.popleft()
                    w.task = t
                    try:
                        w.conn.send((t.tid, t.kind, t.args))
                    except (OSError, BrokenPipeError):
                        w.task = None
                        self._tasks.appendleft(t)

    def _loop(self) -> None:
        while not self._stop:
            try:
                self._reconcile()
                with self._lock:
                    conns = [w.conn for w in self._workers if not w.conn.closed]
                ready = mpc.wait(conns, timeout=0.1) if conns else []
                if not conns:
                    time.sleep(0.1)
                for conn in ready:
                    with self._lock:
                        w = next((x for x in self._workers if x.conn is conn), None)
                    if w is None:
                        continue
                    try:
                        while conn.poll():
                            self._handle(w, conn.recv())
                    except (EOFError, OSError):
                        self._worker_gone(w)
                with self._lock:
                    dead = [w for w in self._workers if not w.proc.is_alive() and not w.conn.closed]
                for w in dead:
                    self._worker_gone(w)
                if time.monotonic() - self._last_stats > 0.5:
                    self._last_stats = time.monotonic()
                    with self._lock:
                        for w in self._workers:
                            w.sample()
                        running = [j for j in self._jobs.values() if j.info.status == "running"]
                    for j in running:
                        self._emit_status(j)
            except Exception:  # noqa: BLE001 - the scheduler must survive anything
                _log.error("scheduler error:\n%s", traceback.format_exc())
                time.sleep(0.2)

    def _worker_gone(self, w: _Worker) -> None:
        """Worker exited: retired/killed on purpose, or crashed (then its task is an error)."""
        with self._lock:
            task, w.task = w.task, None
            if w in self._workers:
                self._workers.remove(w)
        self._kill(w)
        if task is not None and not w.killed:
            _log.error("worker %d died while running %s", w.pid, task.label)
            self._task_failed(task, f"worker process {w.pid} died while running {task.label}")

    def _job_of(self, task: _Task) -> _Job | None:
        with self._lock:
            return self._jobs.get(task.job_id)

    def _handle(self, w: _Worker, msg: tuple) -> None:
        tag = msg[0]
        if tag == "log":
            rec = get_logbus().add_record(msg[1])
            jid = w.task.job_id if w.task else ""
            self._events.put(Event(jid, "log", rec))
            return
        task = w.task
        if tag == "start":
            if task is not None:
                job = self._job_of(task)
                if job is not None and job.info.status == "queued":
                    job.info.status = "running"
                    self._emit_status(job)
            return
        if task is None:  # result of a cancelled task
            return
        job = self._job_of(task)
        if tag == "progress":
            if job is not None:
                d = dict(msg[2])
                if job.t_end > 0 and "t" in d:
                    job.info.progress = min(0.99, float(d["t"]) / job.t_end)
                self._events.put(Event(task.job_id, "progress", d))
            return
        with self._lock:
            w.task = None
            retire = w.retiring
        if retire:
            try:
                w.conn.send(None)
            except (OSError, BrokenPipeError):
                pass
        if tag == "error":
            _log.error("task %s raised:\n%s", task.label, msg[2])
            self._events.put(Event(task.job_id, "error", msg[2]))
            self._task_failed(task, msg[2].strip().splitlines()[-1] if msg[2] else "error")
        elif tag == "done":
            self._task_done(task, msg[2])

    def _task_failed(self, task: _Task, text: str) -> None:
        job = self._job_of(task)
        if job is None:
            return
        if task.kind == "single":
            job.n_pending = 0
            self._events.put(Event(task.job_id, "error", text))
            self._finish(job, "failed", text)
        else:
            from uqkit.model import ModelResult, Status

            self._task_done(task, ModelResult(Status.ERROR, info={"error": text}))

    def _task_done(self, task: _Task, payload: Any) -> None:
        job = self._job_of(task)
        if job is None:
            return
        if task.kind == "single":
            job.result = payload
            job.info.n_done = 1
            job.info.n_failed = 0 if payload.ok else 1
            job.n_pending = 0
            if not payload.ok:
                _log.warning("run %s finished with status %s", payload.run_id, payload.status_name)
            self._finish(job, "done")
            return
        job.study._store(task.run_hash, payload)  # kept even if the job was cancelled meanwhile
        with self._lock:
            job.n_pending = max(0, job.n_pending - 1)
            job.n_new_done += 1
            job.info.n_done += 1
            job.info.n_failed += int(not payload.ok)
            job.info.progress = job.info.n_done / max(1, job.info.n_total)
        if not payload.ok:
            _log.warning("run %s: status %s", task.run_hash, payload.status.name)
        self._events.put(
            Event(
                task.job_id, "progress", {"n_done": job.info.n_done, "n_total": job.info.n_total}
            )  # fmt: skip
        )
        if job.cancelled:
            return
        if job.n_pending == 0:
            self._finish(job, "done")
        else:
            self._emit_status(job)
