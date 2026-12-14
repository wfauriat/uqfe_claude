"""Fake services and a fake RunnerPool for the UI tests (no ufe / uqkit needed)."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from matplotlib.tri import Triangulation

from uqfe_workbench.services.runners import Event, JobInfo

TABLE = [
    dict(
        name="U_max",
        label="U_max",
        unit="m/s",
        default=0.3,
        min=0.05,
        max=2.0,
        step=0.05,
        tooltip="peak inflow",
    ),
    dict(
        name="nu",
        label="nu",
        unit="m2/s",
        default=1e-3,
        min=1e-4,
        max=1e-2,
        step=1e-4,
        tooltip="viscosity",
    ),
    dict(
        name="radius",
        label="radius",
        unit="m",
        default=0.05,
        min=0.01,
        max=0.2,
        step=0.005,
        tooltip="obstacle radius",
    ),
    dict(name="dt", label="dt", unit="s", default=0.01, min=0.001, max=0.1, step=0.001, tooltip=""),
    dict(
        name="t_end", label="t_end", unit="s", default=1.0, min=0.1, max=20.0, step=0.1, tooltip=""
    ),
]


class FakeRecord:
    def __init__(self, params: dict, level: int, mode: str) -> None:
        self.config = {"params": dict(params), "level": level, "mode": mode}
        self.params, self.level, self.mode = dict(params), level, mode
        self.config_hash = "deadbeef"
        self.status, self.status_name, self.ok = 0, "ok", True
        self.scalars = {"C_D": 5.58, "C_L": 0.0106}
        t = np.linspace(0, 1, 50)
        self.histories = (
            {"t": t, "C_D": 5 + 0 * t, "C_L": np.sin(20 * t), "dp": 0.1 + 0 * t}
            if mode == "unsteady"
            else {}
        )

    def geometry_params(self):
        return {"xc": 0.2, "yc": 0.2}


class FakePool:
    """Runs a 'job' for ``duration`` s, emitting progress events; supports cancel."""

    def __init__(self, n: int = 2, duration: float = 0.6, fail: bool = False) -> None:
        self.n, self.duration, self.fail = n, duration, fail
        self._lock = threading.Lock()
        self._events: list[Event] = []
        self._jobs: dict[str, JobInfo] = {}
        self._cancel: set[str] = set()
        self._records: dict[str, FakeRecord] = {}
        self.set_calls: list[int] = []
        self.counter = 0

    def set_n_runners(self, n: int) -> None:
        self.set_calls.append(n)
        self.n = n

    @property
    def n_runners(self) -> int:
        return self.n

    def submit_single(self, params, level, mode, extra=None, name="") -> str:
        self.counter += 1
        jid = f"J{self.counter}"
        job = JobInfo(jid, "single", name, "running")
        self._jobs[jid] = job
        threading.Thread(target=self._work, args=(jid, params, level, mode), daemon=True).start()
        return jid

    def _push(self, ev: Event) -> None:
        with self._lock:
            self._events.append(ev)

    def _work(self, jid, params, level, mode) -> None:
        steps = 12
        for i in range(steps):
            time.sleep(self.duration / steps)
            if jid in self._cancel:
                self._jobs[jid].status = "cancelled"
                self._push(Event(jid, "status", self._jobs[jid]))
                return
            self._jobs[jid].progress = (i + 1) / steps
            self._push(
                Event(
                    jid,
                    "progress",
                    {"t": (i + 1) / steps * params.get("t_end", 1.0), "C_L": float(np.sin(i))},
                )
            )
        if self.fail:
            self._jobs[jid].status = "failed"
            self._push(Event(jid, "error", "Traceback...\nRuntimeError: boom"))
            return
        self._records[jid] = FakeRecord(params, level, mode)
        self._jobs[jid].status = "done"
        self._push(Event(jid, "result", jid))

    def cancel(self, job_id: str) -> None:
        self._cancel.add(job_id)

    def jobs(self):
        return list(self._jobs.values())

    def poll(self):
        with self._lock:
            ev, self._events = self._events, []
        return ev

    def result(self, job_id: str):
        return self._records[job_id]

    def shutdown(self, wait: bool = False) -> None:
        pass


def make_services() -> Any:
    def derived(params):
        return {"Re": params["U_max"] * 0.1 / params["nu"]}

    def validate(params, level=0, mode="steady"):
        return ["radius: too large"] if params["radius"] > 0.15 else []

    def preview_geometry(params, level, with_mesh=True):
        return {"radius": params["radius"], "level": level}

    def field_names(rec):
        return ["speed", "p"]

    tri = Triangulation([0, 1, 0, 1], [0, 0, 1, 1], [[0, 1, 2], [1, 3, 2]])

    case = SimpleNamespace(
        PARAMETERS=TABLE,
        derived=derived,
        validate=validate,
        preview_geometry=preview_geometry,
        regime=lambda params: {"label": "steady", "Re": 20.0, "Re_c": 90.0},
        PRESETS={"DFG 2D-1": {"params": {"U_max": 0.3, "nu": 1e-3}, "level": 0, "mode": "steady"}},
    )
    results = SimpleNamespace(
        field_names=field_names,
        refined_triangulation=lambda level, params: tri,
        field_on_mesh=lambda rec, name: (tri, np.array([0.0, 1.0, 2.0, 3.0])),
        get_field=lambda rec, name: np.array([0.0, 1.0, 2.0, 3.0]),
        qoi_table=lambda rec: [
            {"name": "C_D", "value": 5.58, "lo": 5.57, "hi": 5.59, "ok": True},
            {"name": "C_L", "value": 0.2, "lo": 0.0104, "hi": 0.0110, "ok": False},
        ],
        line_profile=lambda rec, name, p0, p1, n: (np.linspace(0, 1, 10), np.linspace(0, 2, 10)),
        streamline_grid=lambda rec, nx, ny: None,
    )
    fields = SimpleNamespace(
        plot_geometry_preview=lambda fig, preview, mesh=False: fig.add_subplot(111).plot([0, 1]),
        plot_field=lambda fig, tri_, values, **kw: fig.add_subplot(111).tricontourf(tri_, values),
    )
    fields.plot_line_profile = lambda fig, s, v, **kw: fig.add_subplot(111).plot(s, v)
    forces = SimpleNamespace(
        plot_histories=lambda fig, t, cd, cl, dp, window=None: fig.add_subplot(111).plot(t, cl),
        plot_spectrum=lambda fig, t, cl: fig.add_subplot(111).plot(t, cl),
    )
    return SimpleNamespace(case=case, results=results, fields=fields, forces=forces, logbus=None)
