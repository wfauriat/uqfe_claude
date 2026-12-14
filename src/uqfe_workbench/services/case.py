"""Single-case services: parameter table, validation, regime hint, presets, preview, run record.

Parameters are the names of ``ufe_uq.CylinderModel`` (physical values). The inflow is given either
by ``U_max`` or by ``Re = U_mean D / nu`` (mutually exclusive); ``U_mean = 2 U_max / 3`` and the
reference length D = 0.1 (Schaefer & Turek 1996, DFG 2D benchmark). The geometry validity box is the
documented one of ``ufe.mesh.dfg`` (radius 0.035-0.065, yc 0.15-0.25, aspect 0.5-2, |angle| <=
pi/4, xc 0.15-0.3); ``check_geometry`` is the final authority. The regime hint uses the onset map
``docs/results/onset/onset.json`` (critical Reynolds number ``Re_c`` ~ 49 for the reference
geometry; nearest sampled geometry otherwise).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from ufe.dfg.case import D_REF, DFGConfig
from ufe.dfg.case import H as CHANNEL_H
from ufe.dfg.case import L as CHANNEL_L
from ufe.mesh.dfg import MeshInvalidError, check_geometry, make_dfg_mesh
from ufe_uq.model import CylinderModel, params_to_config

STATUS_NAMES = {
    0: "OK",
    1: "DIVERGED",
    2: "NOT_CONVERGED",
    3: "INVALID_INPUT",
    4: "TIMEOUT",
    5: "ERROR",
}
_ONSET_PATH = Path(__file__).resolve().parents[3] / "docs" / "results" / "onset" / "onset.json"


# --------------------------------------------------------------------------------------------
# parameter table
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    unit: str
    default: float
    min: float
    max: float
    step: float
    tooltip: str
    group: str = "flow"  # "flow" | "geometry" | "time"
    decimals: int = 4


PARAMS: tuple[ParamSpec, ...] = (
    ParamSpec("U_max", "Peak inflow velocity U_max", "m/s", 0.3, 0.02, 3.0, 0.05,
              "Peak of the parabolic inflow profile (DFG 2D-1: 0.3, 2D-2: 1.5). Exclusive with Re.",
              "flow", 3),
    ParamSpec("Re", "Reynolds number Re", "-", 20.0, 1.0, 400.0, 1.0,
              "Re = U_mean D / nu with D = 0.1 and U_mean = 2 U_max / 3. Exclusive with U_max.",
              "flow", 2),
    ParamSpec("nu", "Kinematic viscosity nu", "m^2/s", 1e-3, 1e-4, 1e-2, 1e-4,
              "Kinematic viscosity (DFG: 1e-3).", "flow", 5),
    ParamSpec("inflow_asym", "Inflow asymmetry alpha", "-", 0.0, -0.6, 0.6, 0.05,
              "u(y) = U_max 4s(1-s)(1 + alpha (2s-1)); flux (and Re) independent of alpha.",
              "flow", 3),
    ParamSpec("xc", "Obstacle x-centre", "m", 0.2, 0.15, 0.3, 0.01,
              "Streamwise position of the obstacle centre.", "geometry", 3),
    ParamSpec("yc", "Obstacle y-centre", "m", 0.2, 0.15, 0.25, 0.005,
              "Cross-stream position of the obstacle centre (channel centre line 0.205).",
              "geometry", 3),
    ParamSpec("radius", "Obstacle radius", "m", 0.05, 0.035, 0.065, 0.0025,
              "Radius of the circle with the area of the obstacle.", "geometry", 4),
    ParamSpec("aspect", "Aspect ratio b/a", "-", 1.0, 0.5, 2.0, 0.05,
              "Ellipse axis ratio at fixed area (a = r/sqrt(aspect), b = r sqrt(aspect)).",
              "geometry", 3),
    ParamSpec("angle", "Obstacle angle", "rad", 0.0, -math.pi / 4, math.pi / 4, 0.05,
              "Rotation of the ellipse (counter-clockwise).", "geometry", 3),
    ParamSpec("dt", "Time step dt", "-", 0.0, 0.0, 0.05, 0.001,
              "Unsteady time step; 0 = solver default (CFL-type rule).", "time", 4),
    ParamSpec("t_end", "End time t_end", "-", 0.0, 0.0, 400.0, 1.0,
              "Hard cap on the simulated time (unsteady); 0 = solver default.", "time", 2),
)  # fmt: skip
PARAM_BY_NAME = {p.name: p for p in PARAMS}
INFLOW_KEYS = ("U_max", "Re")
MODES = ("steady", "unsteady")
LEVELS = (0, 1, 2)


def default_params(inflow: str = "U_max") -> dict[str, float]:
    """Defaults of every adapter parameter (``inflow`` chooses U_max or Re; dt, t_end omitted)."""
    skip = {"Re" if inflow == "U_max" else "U_max", "dt", "t_end"}
    return {p.name: p.default for p in PARAMS if p.name not in skip}


def derived(params: dict[str, float]) -> dict[str, float]:
    """Derived inflow quantities of a parameter dict: Re, U_mean, U_max, nu."""
    nu = float(params.get("nu", 1e-3))
    if "Re" in params and "U_max" not in params:
        u_max = 1.5 * float(params["Re"]) * nu / D_REF
    else:
        u_max = float(params.get("U_max", 0.3))
    u_mean = 2.0 * u_max / 3.0
    return {"Re": u_mean * D_REF / nu, "U_mean": u_mean, "U_max": u_max, "nu": nu}


def validate(params: dict[str, float], level: int = 0, mode: str = "steady") -> list[str]:
    """Human-readable problems (empty list = valid): unknown names, ranges, geometry validity."""
    errs: list[str] = []
    if level not in LEVELS:
        errs.append(f"level must be one of {LEVELS}")
    if mode not in MODES:
        errs.append(f"mode must be one of {MODES}")
    unknown = sorted(set(params) - set(PARAM_BY_NAME))
    if unknown:
        errs.append(f"unknown parameter(s): {unknown}")
    if "Re" in params and "U_max" in params:
        errs.append("give either U_max or Re, not both")
    for k, v in params.items():
        spec = PARAM_BY_NAME.get(k)
        if spec is None:
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            errs.append(f"{k}: not a number")
            continue
        if not math.isfinite(x):
            errs.append(f"{k}: not finite")
        elif not spec.min - 1e-12 <= x <= spec.max + 1e-12:
            errs.append(f"{k} = {x:g} outside [{spec.min:g}, {spec.max:g}] {spec.unit}".rstrip())
    if errs:
        return errs
    try:
        cfg = params_to_config(dict(params), DFGConfig())
        check_geometry(cfg.geometry())
    except (ValueError, MeshInvalidError) as exc:
        errs.append(str(exc))
    return errs


# --------------------------------------------------------------------------------------------
# presets
# --------------------------------------------------------------------------------------------
PRESETS: dict[str, dict[str, Any]] = {
    "DFG 2D-1": {"params": {"U_max": 0.3, "nu": 1e-3}, "level": 0, "mode": "steady", "extra": {}},
    "DFG 2D-2": {"params": {"U_max": 1.5, "nu": 1e-3}, "level": 0, "mode": "unsteady", "extra": {}},
}


def preset(name: str) -> dict[str, Any]:
    """Deep copy of a preset ``{"params", "level", "mode", "extra"}`` (a project ``case`` dict)."""
    p = PRESETS[name]
    return {"params": dict(p["params"]), "level": p["level"], "mode": p["mode"],
            "extra": dict(p["extra"])}  # fmt: skip


def match_preset(config: dict[str, Any], mode: str | None = None) -> str | None:
    """Name of the DFG preset a config dict (``DFGConfig.to_dict()``) corresponds to, if any."""
    c = config
    mode = mode or c.get("mode")
    ref_geo = (
        math.isclose(c.get("xc", 0), 0.2, abs_tol=1e-9)
        and math.isclose(c.get("yc", 0), 0.2, abs_tol=1e-9)
        and math.isclose(c.get("a", 0), 0.05, abs_tol=1e-9)
        and math.isclose(c.get("b", 0), 0.05, abs_tol=1e-9)
        and abs(c.get("angle", 1)) < 1e-9
        and abs(c.get("inflow_asym", 1)) < 1e-9
        and math.isclose(c.get("nu", 0), 1e-3, rel_tol=1e-9)
    )
    if not ref_geo:
        return None
    if mode == "steady" and math.isclose(c.get("U_max", 0), 0.3, rel_tol=1e-9):
        return "DFG 2D-1"
    if mode == "unsteady" and math.isclose(c.get("U_max", 0), 1.5, rel_tol=1e-9):
        return "DFG 2D-2"
    return None


# --------------------------------------------------------------------------------------------
# regime hint
# --------------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _onset() -> dict[str, Any] | None:
    for p in (_ONSET_PATH, Path.cwd() / "docs" / "results" / "onset" / "onset.json"):
        if p.exists():
            try:
                return json.loads(p.read_text())
            except (OSError, ValueError):
                return None
    return None


def regime(params: dict[str, float]) -> dict[str, Any]:
    """Flow-regime hint: ``{"label": steady|near onset|shedding|unknown, "Re", "Re_c", "text"}``.

    ``Re_c`` is that of the nearest sampled geometry of the onset map (radius, yc, asymmetry,
    aspect, angle, normalised by their ranges); "near onset" = within the map's safety factor
    (Re_c / 1.25 .. Re_c x 1.25).
    """
    re = derived(params)["Re"]
    data = _onset()
    if not data:
        return {"label": "unknown", "Re": re, "Re_c": None,
                "text": "onset map not available"}  # fmt: skip
    re_c = float(data["Re_c_reference"])
    keys = ("radius", "yc", "inflow_asym", "aspect", "angle")
    rng = {k: (PARAM_BY_NAME[k].max - PARAM_BY_NAME[k].min) or 1.0 for k in keys}
    best, best_d = None, math.inf
    for s in data.get("samples", []):
        if s.get("status") != "ok" or s.get("level", 0) != 0 or "Re_c" not in s:
            continue
        d = sum(
            ((float(params.get(k, PARAM_BY_NAME[k].default)) - float(s.get(k, 0.0))) / rng[k]) ** 2
            for k in keys
        )
        if d < best_d:
            best, best_d = s, d
    if best is not None:
        re_c = float(best["Re_c"])
    f = float(data.get("safety_margin_factor", 1.25))
    if re < re_c / f:
        label = "steady"
    elif re > re_c * f:
        label = "shedding"
    else:
        label = "near onset"
    return {"label": label, "Re": re, "Re_c": re_c,
            "text": f"{label}: Re = {re:.1f}, estimated Re_c = {re_c:.1f}"}  # fmt: skip


# --------------------------------------------------------------------------------------------
# preview
# --------------------------------------------------------------------------------------------
@dataclass
class GeometryPreview:
    valid: bool
    message: str
    outline: np.ndarray  # (n, 2) closed obstacle outline
    channel: tuple[float, float, float, float]  # x0, y0, x1, y1
    inflow_y: np.ndarray
    inflow_u: np.ndarray
    points: np.ndarray | None  # morphed mesh vertices (nv, 2)
    triangles: np.ndarray | None  # (nt, 3)
    level: int = 0
    centre: tuple[float, float] = (0.2, 0.2)


def preview_geometry(
    params: dict[str, float], level: int = 0, with_mesh: bool = True
) -> GeometryPreview:
    """Obstacle outline, channel box, inflow profile and (optionally) the morphed mesh."""
    y = np.linspace(0.0, CHANNEL_H, 101)
    channel = (0.0, 0.0, CHANNEL_L, CHANNEL_H)
    try:
        cfg = params_to_config(dict(params), DFGConfig(level=level))
    except ValueError as exc:
        return GeometryPreview(
            False, str(exc), np.zeros((0, 2)), channel, y, np.zeros_like(y), None, None, level
        )
    geom = cfg.geometry()
    outline = geom.boundary_point(np.linspace(0.0, 2 * np.pi, 241))
    u = cfg.inflow(y)
    ok, msg, pts, tri = True, "", None, None
    try:
        check_geometry(geom)
        if with_mesh:
            m = make_dfg_mesh(level, geom)
            pts, tri = m.points, m.triangles
    except MeshInvalidError as exc:
        ok, msg = False, str(exc)
    return GeometryPreview(ok, msg, outline, channel, y, u, pts, tri, level, (cfg.xc, cfg.yc))


def campaign_model_id(mode: str, level: int, extra: dict[str, Any] | None = None) -> str:
    """Study ``model_id`` of GUI campaigns (stable across processes; part of every run hash)."""
    tag = ""
    if extra:
        txt = json.dumps(_jsonable(extra), sort_keys=True)
        tag = "-" + hashlib.sha1(txt.encode()).hexdigest()[:8]
    return f"cyl-{mode}-L{level}{tag}"


# --------------------------------------------------------------------------------------------
# run record and run_case
# --------------------------------------------------------------------------------------------
@dataclass
class RunRecord:
    """Result of one case: config (``DFGConfig.to_dict()``), identity hash, outputs, provenance."""

    config: dict[str, Any]
    config_hash: str
    status: int
    scalars: dict[str, float] = field(default_factory=dict)
    fields: dict[str, np.ndarray] = field(default_factory=dict)
    histories: dict[str, np.ndarray] = field(default_factory=dict)  # t, C_D, C_L, dp (unsteady)
    info: dict[str, Any] = field(default_factory=dict)
    level: int = 0
    mode: str = "steady"
    params: dict[str, float] = field(default_factory=dict)  # the user-level inputs
    created: float = field(default_factory=time.time)
    # opt-in field frames of an unsteady run: {"t" (n,), "u" (n, 2 N_P2), "p" (n, N_P1), "mode"}
    snapshots: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.status == 0

    @property
    def status_name(self) -> str:
        return STATUS_NAMES.get(int(self.status), str(self.status))

    @property
    def run_id(self) -> str:
        return self.config_hash

    def geometry_params(self) -> dict[str, float]:
        c = self.config
        return {k: float(c[k]) for k in ("xc", "yc", "a", "b", "angle") if k in c}

    # -- persistence (JSON meta + npz arrays) ----------------------------------------------
    def save(self, directory: str | Path, run_id: str | None = None) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        rid = run_id or self.run_id
        meta = {
            "config": self.config, "config_hash": self.config_hash, "status": int(self.status),
            "scalars": self.scalars, "info": _jsonable(self.info), "level": self.level,
            "mode": self.mode, "params": self.params, "created": self.created,
        }  # fmt: skip
        arrays = {f"f__{k}": np.asarray(v) for k, v in self.fields.items()}
        arrays.update({f"h__{k}": np.asarray(v) for k, v in self.histories.items()})
        if self.snapshots:
            arrays.update({f"s__{k}": np.asarray(v) for k, v in self.snapshots.items()})
        (d / f"{rid}.json").write_text(json.dumps(meta, indent=1))
        np.savez_compressed(d / f"{rid}.npz", **arrays)
        return d / f"{rid}.json"

    @classmethod
    def load(cls, directory: str | Path, run_id: str) -> RunRecord:
        d = Path(directory)
        meta = json.loads((d / f"{run_id}.json").read_text())
        with np.load(d / f"{run_id}.npz") as z:
            flds = {k[3:]: np.array(z[k]) for k in z.files if k.startswith("f__")}
            hist = {k[3:]: np.array(z[k]) for k in z.files if k.startswith("h__")}
            snap = {k[3:]: np.array(z[k]) for k in z.files if k.startswith("s__")} or None
        if snap and "mode" in snap:
            snap["mode"] = str(snap["mode"])
        return cls(
            meta["config"], meta["config_hash"], int(meta["status"]), meta["scalars"], flds, hist,
            meta["info"], int(meta["level"]), meta["mode"], meta.get("params", {}),
            meta.get("created", 0.0), snap,
        )  # fmt: skip


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    return str(o)


def run_case(
    params: dict[str, float],
    level: int = 0,
    mode: str = "steady",
    extra: dict[str, Any] | None = None,
    progress: Callable[[dict], None] | None = None,
) -> RunRecord:
    """Run one case through ``ufe_uq.CylinderModel`` (never raises; failures are data).

    ``progress`` (unsteady only) receives ``{"t", "step", "C_D", "C_L"}`` every few steps. Used
    inside runner workers and for in-process short runs.
    """
    params = {k: float(v) for k, v in params.items()}
    base = DFGConfig(extra=dict(extra or {}))
    model = CylinderModel(level=level, mode=mode, base=base, progress=progress)
    try:
        cfg = model.config(params).to_dict()
        chash = model.config(params).hash()
    except ValueError:
        cfg, chash = {}, ""
    res = model(params)
    info = dict(res.info)
    hist = info.pop("history", None) or {}
    snaps = info.pop("snapshots", None)
    chash = chash or str(info.get("config_hash", ""))
    return RunRecord(
        config=cfg, config_hash=chash, status=int(res.status), scalars=dict(res.scalars),
        fields={k: np.asarray(v) for k, v in res.fields.items()},
        histories={k: np.asarray(v) for k, v in hist.items()}, info=info, level=level, mode=mode,
        params=params, snapshots=snaps,
    )  # fmt: skip
