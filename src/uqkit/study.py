"""Resumable, optionally parallel study runner.

Each run is keyed by ``config_hash({"model_id": ..., "params": {...}})`` and stored atomically as
``<directory>/runs/<hash>.npz`` (+ ``.json``) as soon as it finishes; re-running skips existing
results. Exceptions in the model become ``Status.ERROR`` with the traceback in ``info``.

Parallelism uses ``ProcessPoolExecutor`` (forkserver, else spawn); BLAS/OpenMP threads are set to 1
in the workers. Per-run ``timeout`` is enforced inside the worker with ``SIGALRM`` (Unix, main
thread): it interrupts Python-level code, not long-running C calls that never return to the
interpreter.

Cooperative cancellation: ``Study.run(..., should_stop=callable)`` is polled between runs; once it
returns True no further run is started, runs already in flight finish and are stored, and the
returned Dataset contains the completed runs only (in design order). Re-running resumes.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing as mp
import os
import signal
import sys
import tempfile
import time
import traceback
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np

from .data import Dataset
from .hashing import config_hash, to_jsonable
from .model import Model, ModelResult, Status
from .space import ParameterSpace

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


class _Timeout(Exception):
    pass


def _execute(model: Model, params: dict[str, float], timeout: float | None) -> ModelResult:
    """Run one model evaluation, never raising; records ``info['wall_time']``."""
    t0 = time.perf_counter()
    use_alarm = timeout is not None and hasattr(signal, "SIGALRM")
    old = None
    try:
        if use_alarm:

            def _handler(signum: int, frame: Any) -> None:
                raise _Timeout()

            old = signal.signal(signal.SIGALRM, _handler)
            signal.setitimer(signal.ITIMER_REAL, float(timeout))  # type: ignore[arg-type]
        res = model(params)
        if not isinstance(res, ModelResult):
            raise TypeError(f"model returned {type(res).__name__}, expected ModelResult")
    except _Timeout:
        res = ModelResult(Status.TIMEOUT, info={"message": f"timeout after {timeout} s"})
    except BaseException as exc:  # noqa: BLE001 - model errors must never kill the study
        if isinstance(exc, KeyboardInterrupt):
            raise
        res = ModelResult(
            Status.ERROR,
            info={"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()},
        )
    finally:
        if use_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)  # type: ignore[arg-type]
    res.info = dict(res.info)
    res.info["wall_time"] = time.perf_counter() - t0
    return res


def _worker_init() -> None:
    for v in _THREAD_VARS:
        os.environ[v] = "1"


def _worker(args: tuple[Model, dict[str, float], float | None]) -> ModelResult:
    model, params, timeout = args
    return _execute(model, params, timeout)


@contextlib.contextmanager
def _single_thread_env() -> Iterator[None]:
    saved = {v: os.environ.get(v) for v in _THREAD_VARS}
    for v in _THREAD_VARS:
        os.environ[v] = "1"
    try:
        yield
    finally:
        for v, s in saved.items():
            if s is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = s


def _atomic_write(path: Path, writer: Any, suffix: str) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=suffix)
    os.close(fd)
    try:
        writer(tmp)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Study:
    """Run a model over many parameter points with caching on disk."""

    def __init__(
        self, model: Model, space: ParameterSpace, directory: str | Path, model_id: str
    ) -> None:
        self.model, self.space, self.model_id = model, space, model_id
        self.directory = Path(directory)
        self.runs_dir = self.directory / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    # -- storage -------------------------------------------------------------------------
    def run_hash(self, params: dict[str, float]) -> str:
        return config_hash({"model_id": self.model_id, "params": params})

    def _paths(self, h: str) -> tuple[Path, Path]:
        return self.runs_dir / f"{h}.npz", self.runs_dir / f"{h}.json"

    def _store(self, h: str, res: ModelResult) -> None:
        npz, js = self._paths(h)
        arrays = {f"f__{k}": np.asarray(v, float) for k, v in res.fields.items()}
        arrays.update({f"s__{k}": np.asarray(v, float) for k, v in res.scalars.items()})
        # JSON first, npz last: the npz is the completion marker checked by `_exists`.
        _atomic_write(js, lambda p: Path(p).write_text(json.dumps(to_jsonable(res.info))), ".json")
        _atomic_write(
            npz,
            lambda p: np.savez(p, status=np.int64(int(res.status)), **arrays),
            ".npz",
        )

    def _exists(self, h: str) -> bool:
        npz, js = self._paths(h)
        return npz.exists() and js.exists()

    def _load(self, h: str) -> ModelResult:
        npz, js = self._paths(h)
        with np.load(npz) as z:
            status = Status(int(z["status"]))
            scalars = {k[3:]: float(z[k]) for k in z.files if k.startswith("s__")}
            fields = {k[3:]: np.array(z[k]) for k in z.files if k.startswith("f__")}
        return ModelResult(status, scalars, fields, json.loads(js.read_text()))

    # -- running -------------------------------------------------------------------------
    def _as_array(self, X: Any) -> np.ndarray:
        if isinstance(X, (list, tuple)) and X and isinstance(X[0], dict):
            return np.array([[float(d[n]) for n in self.space.names] for d in X])
        return np.atleast_2d(np.asarray(X, float))

    def run(
        self,
        X: Any,
        n_workers: int = 1,
        timeout: float | None = None,
        progress: bool = True,
        should_stop: Callable[[], bool] | None = None,
    ) -> Dataset:
        """Run (or load from cache) every row of ``X`` (``should_stop``: see module docstring)."""
        X = self._as_array(X)
        dicts = self.space.as_dicts(X)
        hashes = [self.run_hash(p) for p in dicts]
        todo: dict[str, dict[str, float]] = {}
        for h, p in zip(hashes, dicts, strict=True):
            if h not in todo and not self._exists(h):
                todo[h] = p
        if todo:
            self._run_batch(todo, n_workers, timeout, progress, should_stop)
        elif progress:
            print(f"[study] all {len(hashes)} runs cached", file=sys.stderr)
        # fixed parameters are overridden by their value in as_dicts: reflect that in X
        Xd = np.array([[d[n] for n in self.space.names] for d in dicts])
        keep = [i for i, h in enumerate(hashes) if self._exists(h)]  # all, unless stopped early
        results = {hashes[i]: self._load(hashes[i]) for i in dict.fromkeys(keep)}
        Xk = Xd[keep].reshape(len(keep), len(self.space.names))
        return Dataset.from_results(
            self.space, Xk, [results[hashes[i]] for i in keep], [hashes[i] for i in keep]
        )

    def _run_batch(
        self,
        todo: dict[str, dict[str, float]],
        n_workers: int,
        timeout: float | None,
        prog: bool,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        total, done, t0 = len(todo), 0, time.perf_counter()

        def report() -> None:
            if prog and (done == total or done % max(1, total // 10) == 0):
                print(
                    f"[study] {done}/{total} done ({time.perf_counter() - t0:.1f} s)",
                    file=sys.stderr,
                )

        if n_workers <= 1:
            for h, p in todo.items():
                if should_stop is not None and should_stop():
                    return
                self._store(h, _execute(self.model, p, timeout))
                done += 1
                report()
            return
        method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
        with (
            _single_thread_env(),
            ProcessPoolExecutor(
                n_workers, mp_context=mp.get_context(method), initializer=_worker_init
            ) as pool,
        ):
            pending = deque(todo.items())
            inflight: dict[Any, str] = {}
            while pending or inflight:
                stop = should_stop is not None and should_stop()
                if stop:
                    pending.clear()
                while pending and len(inflight) < n_workers:
                    h, p = pending.popleft()
                    inflight[pool.submit(_worker, (self.model, p, timeout))] = h
                if not inflight:
                    break
                done_set, _ = wait(
                    inflight, timeout=0.1 if should_stop is not None else None,
                    return_when=FIRST_COMPLETED,
                )  # fmt: skip
                for fut in done_set:
                    h = inflight.pop(fut)
                    try:
                        res = fut.result()
                    except Exception as exc:  # e.g. BrokenProcessPool, unpicklable result
                        res = ModelResult(
                            Status.ERROR,
                            info={
                                "error": f"{type(exc).__name__}: {exc}",
                                "wall_time": float("nan"),
                            },
                        )
                    self._store(h, res)
                    done += 1
                    report()


def throughput_benchmark(
    model: Model,
    X: np.ndarray,
    worker_counts: list[int] | tuple[int, ...] = (1, 2, 4),
    space: ParameterSpace | None = None,
    names: list[str] | None = None,
) -> dict[int, float]:
    """Runs per second for each worker count (fresh cache each time).

    Provide ``space`` or ``names`` (column names of ``X``)."""
    from .space import Parameter, Uniform

    X = np.atleast_2d(np.asarray(X, float))
    if space is None:
        names = names or [f"x{i}" for i in range(X.shape[1])]
        space = ParameterSpace([Parameter(n, Uniform(-1e9, 1e9)) for n in names])
    out: dict[int, float] = {}
    for w in worker_counts:
        with tempfile.TemporaryDirectory() as tmp:
            st = Study(model, space, tmp, model_id=f"bench-{w}")
            t0 = time.perf_counter()
            st.run(X, n_workers=w, progress=False)
            out[w] = len(X) / (time.perf_counter() - t0)
    return out
