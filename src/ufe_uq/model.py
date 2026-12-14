"""CylinderModel: ufe DFG cylinder solver as a uqkit model (picklable, process-pool safe).

Parameter names (physical values, dict -> DFGConfig):
  U_max        peak inflow velocity (default base.U_max); mutually exclusive with Re
  nu           kinematic viscosity
  Re           Reynolds number Ubar D / nu; sets U_max = 1.5 Re nu / D (D = 0.1)
  inflow_asym  inflow asymmetry alpha
  xc, yc       obstacle centre
  radius       circle radius (a = b = radius)
  aspect       b/a at fixed area of a circle of ``radius`` (reference radius 0.05 if absent):
               a = r / sqrt(aspect), b = r sqrt(aspect)
  angle        obstacle rotation (rad)
  dt, t_end    time stepping (unsteady)
Anything else raises ValueError (reported as INVALID_INPUT). ``radius``/``aspect`` may not be
combined with explicit a/b (not exposed). Status codes are mapped by integer value
(ufe RunStatus == uqkit Status). Solver exceptions -> Status.ERROR with the traceback in
``info["traceback"]``; invalid geometry -> INVALID_INPUT. Non-finite outputs are never reported OK.
"""

from __future__ import annotations

import math
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ufe.dfg.case import D_REF, DFGConfig, RunResult
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.dfg import MeshInvalidError, make_dfg_mesh
from ufe_uq import fields as F
from uqkit.model import ModelResult, Status

KNOWN = {
    "U_max", "nu", "Re", "inflow_asym", "xc", "yc", "radius", "aspect", "angle", "dt", "t_end",
}  # fmt: skip
R_REF = 0.05
STEADY_FIELDS = ("u_x", "u_y", "p", "speed", "vorticity")
UNSTEADY_FIELDS = ("u_x_mean", "u_y_mean", "p_mean", "u_rms", "p_rms", "v_h1_amp", "speed",
                   "vorticity")  # fmt: skip
_SPACES: dict[tuple, tuple[P2Space, P1Space]] = {}


def _spaces(config: DFGConfig) -> tuple[P2Space, P1Space]:
    key = (config.level, config.xc, config.yc, config.a, config.b, config.angle)
    if key not in _SPACES:
        if len(_SPACES) >= 4:
            _SPACES.pop(next(iter(_SPACES)))
        V = P2Space(make_dfg_mesh(config.level, config.geometry()))
        _SPACES[key] = (V, P1Space(V))
    return _SPACES[key]


def params_to_config(params: dict[str, float], base: DFGConfig) -> DFGConfig:
    unknown = set(params) - KNOWN
    if unknown:
        raise ValueError(f"unknown parameter(s): {sorted(unknown)}")
    p = {k: float(v) for k, v in params.items()}
    if "Re" in p and "U_max" in p:
        raise ValueError("give either U_max or Re, not both")
    kw: dict[str, Any] = {
        k: p[k]
        for k in ("U_max", "nu", "inflow_asym", "xc", "yc", "angle", "dt", "t_end")
        if k in p
    }
    nu = kw.get("nu", base.nu)
    if "Re" in p:
        kw["U_max"] = 1.5 * p["Re"] * nu / D_REF
    if "radius" in p or "aspect" in p:
        r = p.get("radius", R_REF)
        asp = p.get("aspect", 1.0)
        if r <= 0 or asp <= 0:
            raise ValueError("radius and aspect must be positive")
        kw["a"], kw["b"] = r / math.sqrt(asp), r * math.sqrt(asp)
    if nu <= 0:
        raise ValueError("nu must be positive")
    return base.replace(**kw)


@dataclass
class CylinderModel:
    level: int = 0
    mode: str = "steady"
    base: DFGConfig = field(default_factory=DFGConfig)
    fields: tuple[str, ...] | None = None
    checkpoint_dir: str | None = None
    # optional plain-Python callback for unsteady runs (see ufe.dfg.unsteady.run_unsteady)
    progress: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.mode not in ("steady", "unsteady"):
            raise ValueError("mode must be 'steady' or 'unsteady'")
        if self.fields is None:
            self.fields = STEADY_FIELDS if self.mode == "steady" else UNSTEADY_FIELDS
        self.fields = tuple(self.fields)
        for n in self.fields:
            F.field_kind(n)

    # -- helpers --------------------------------------------------------------------------
    def config(self, params: dict[str, float]) -> DFGConfig:
        return params_to_config(params, self.base.replace(level=self.level, mode=self.mode))

    def field_weights(self, name: str):
        return F.field_weights(self.level, name)

    def node_coordinates(self, name: str) -> np.ndarray:
        return F.node_coordinates(self.level, name)

    def _derive(self, res: RunResult) -> dict[str, np.ndarray]:
        raw = res.fields
        ux = raw.get("u_x", raw.get("u_x_mean"))
        uy = raw.get("u_y", raw.get("u_y_mean"))
        out: dict[str, np.ndarray] = {}
        for n in self.fields:
            if n in raw:
                out[n] = np.asarray(raw[n], float)
            elif n == "speed":
                out[n] = F.speed(ux, uy)
            elif n == "vorticity":
                V, Q = _spaces(res.config)
                out[n] = F.vorticity(V, Q, ux, uy)
            else:
                raise KeyError(f"field {n!r} not provided by the solver")
        return out

    # -- main call ------------------------------------------------------------------------
    def __call__(self, params: dict[str, float]) -> ModelResult:
        t0 = time.perf_counter()
        try:
            cfg = self.config(params)
        except ValueError as exc:
            return ModelResult(Status.INVALID_INPUT, info={"message": str(exc), "wall_time": 0.0})
        info: dict[str, Any] = {"config_hash": cfg.hash()}
        try:
            if self.mode == "steady":
                from ufe.dfg.steady import run_steady

                res = run_steady(cfg)
            else:
                from ufe.dfg.unsteady import run_unsteady

                res = run_unsteady(cfg, self.checkpoint_dir, progress=self.progress)
            status = Status(int(res.status))
            info.update({k: v for k, v in res.info.items() if k != "residual_history"})
            scalars: dict[str, float] = {}
            flds: dict[str, np.ndarray] = {}
            if status == Status.OK:
                scalars = {k: float(v) for k, v in res.scalars.items()}
                scalars.setdefault("Re", cfg.Re)
                flds = self._derive(res)
                bad = [k for k, v in scalars.items() if not np.isfinite(v)]
                bad += [k for k, v in flds.items() if not np.all(np.isfinite(v))]
                if bad:
                    status = Status.DIVERGED
                    info["message"] = f"non-finite outputs: {bad}"
                    scalars, flds = {}, {}
        except MeshInvalidError as exc:
            status, scalars, flds = Status.INVALID_INPUT, {}, {}
            info["message"] = str(exc)
        except Exception as exc:
            status, scalars, flds = Status.ERROR, {}, {}
            info.update(message=repr(exc), traceback=traceback.format_exc())
        info["wall_time_total"] = time.perf_counter() - t0
        info.setdefault("wall_time", info["wall_time_total"])
        return ModelResult(status, scalars, flds, info)
