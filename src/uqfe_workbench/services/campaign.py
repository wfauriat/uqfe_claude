"""Campaign (DOE) services: parameter-space model, validation, designs, cost, dataset browsing.

Pure Python (no Qt). Thin layer over ``uqkit.space`` / ``uqkit.doe`` / ``uqkit.data`` and
``ufe`` geometry validation. Sources: designs follow ``uqkit.doe`` (McKay et al. 1979; Saltelli et
al. 2010; Morris 1991); cost defaults are the measured values of ``docs/verification/cost.md``.

Designs are generated over the *varying* parameters only (role != "fixed"); fixed parameters are
filled with their Dirac value so the returned ``X`` always has one column per space parameter.
"""

from __future__ import annotations

import itertools
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ufe.dfg.case import DFGConfig
from ufe.mesh.dfg import MeshInvalidError, check_geometry
from ufe_uq.model import KNOWN, params_to_config
from uqkit import doe
from uqkit.data import Dataset
from uqkit.model import Status
from uqkit.space import Distribution, Parameter, ParameterSpace

ROLES = ("uncertain", "design", "calibrated", "fixed")
DESIGN_KINDS = ("mc", "lhs", "sobol", "saltelli", "morris")
GEOMETRY_PARAMS = ("xc", "yc", "radius", "aspect", "angle")


# ----------------------------------------------------------------------------------------------
# parameter-space editing model
# ----------------------------------------------------------------------------------------------
def distribution_kinds() -> dict[str, tuple[str, ...]]:
    """Registered distribution kinds -> their parameter names (for the editor's combo boxes)."""
    return {k: tuple(c._fields) for k, c in Distribution._registry.items()}


@dataclass
class SpaceRow:
    """One row of the editor table: name, distribution kind + params, role, unit."""

    name: str
    kind: str = "uniform"
    params: dict[str, float] = field(default_factory=dict)
    role: str = "uncertain"
    unit: str = ""
    description: str = ""

    def to_parameter(self) -> Parameter:
        dist = Distribution.from_dict(
            {"kind": self.kind, **{k: float(v) for k, v in self.params.items()}}
        )
        return Parameter(self.name, dist, self.role, self.unit, self.description)

    @classmethod
    def from_parameter(cls, p: Parameter) -> SpaceRow:
        d = p.dist.to_dict()
        kind = d.pop("kind")
        return cls(p.name, kind, d, p.role, p.unit, p.description)


def default_rows(mode: str = "steady") -> list[SpaceRow]:
    """Starting point of the editor: Re, yc, radius uncertain; the rest fixed at nominal."""
    re_lo, re_hi = (10.0, 30.0) if mode == "steady" else (100.0, 140.0)
    return [
        SpaceRow("Re", "uniform", {"lo": re_lo, "hi": re_hi}, "uncertain", "-"),
        SpaceRow("yc", "uniform", {"lo": 0.18, "hi": 0.22}, "uncertain", "m"),
        SpaceRow("radius", "uniform", {"lo": 0.04, "hi": 0.06}, "uncertain", "m"),
        SpaceRow("aspect", "dirac", {"value": 1.0}, "fixed", "-"),
        SpaceRow("angle", "dirac", {"value": 0.0}, "fixed", "rad"),
        SpaceRow("inflow_asym", "dirac", {"value": 0.0}, "fixed", "-"),
    ]


def rows_to_space(rows: list[SpaceRow]) -> ParameterSpace:
    return ParameterSpace([r.to_parameter() for r in rows])


def space_to_rows(space: ParameterSpace) -> list[SpaceRow]:
    return [SpaceRow.from_parameter(p) for p in space.params]


def space_to_json(space: ParameterSpace, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(space.to_dict(), indent=1))
    return path


def space_from_json(path: str | Path) -> ParameterSpace:
    return ParameterSpace.from_dict(json.loads(Path(path).read_text()))


def varying_names(space: ParameterSpace) -> list[str]:
    return [p.name for p in space.params if p.role != "fixed"]


# ----------------------------------------------------------------------------------------------
# validation against the geometry box and the onset map
# ----------------------------------------------------------------------------------------------
@dataclass
class Issue:
    severity: str  # "error" | "warning" | "info"
    message: str
    param: str = ""


def _onset_json_path() -> Path | None:
    here = Path(__file__).resolve()
    for root in [Path.cwd(), *here.parents]:
        p = root / "docs" / "results" / "onset" / "onset.json"
        if p.exists():
            return p
    return None


def load_onset(path: str | Path | None = None) -> dict[str, Any] | None:
    p = Path(path) if path else _onset_json_path()
    if p is None or not p.exists():
        return None
    d = json.loads(p.read_text())
    d.pop("samples", None)
    return d


def _re_range(space: ParameterSpace) -> tuple[float, float] | None:
    """Range of Re = (2/3) U_max D / nu over the space, from Re or from U_max (and nu)."""
    names = space.names
    b = {n: space.bounds()[i] for i, n in enumerate(names)}
    if "Re" in b:
        return float(b["Re"][0]), float(b["Re"][1])
    if "U_max" in b:
        nu = b.get("nu", np.array([DFGConfig().nu] * 2))
        return (
            float((2 / 3) * b["U_max"][0] * 0.1 / nu[1]),
            float((2 / 3) * b["U_max"][1] * 0.1 / nu[0]),
        )
    return None


def validate_space(
    space: ParameterSpace, mode: str = "steady", onset: dict[str, Any] | None = None
) -> list[Issue]:
    """Structural checks, geometry validity at the corners of the box, onset straddling."""
    out: list[Issue] = []
    names = space.names
    for n in names:
        if n not in KNOWN:
            out.append(Issue("error", f"unknown solver parameter {n!r}", n))
    if "Re" in names and "U_max" in names:
        out.append(Issue("error", "give either Re or U_max, not both", "Re"))
    if out:
        return out
    # geometry corners
    bnds = space.bounds()
    nom = space.nominal()
    geo = [n for n in names if n in GEOMETRY_PARAMS]
    base = DFGConfig()
    varying = [n for n in geo if bnds[names.index(n)][0] < bnds[names.index(n)][1]]
    n_bad, n_tot = 0, 0
    first_msg = ""
    for combo in itertools.product((0, 1), repeat=len(varying)):
        p = {n: nom[n] for n in geo}
        for n, c in zip(varying, combo, strict=True):
            p[n] = float(bnds[names.index(n)][c])
        n_tot += 1
        try:
            check_geometry(params_to_config(p, base).geometry())
        except (MeshInvalidError, ValueError) as exc:
            n_bad += 1
            first_msg = first_msg or str(exc)
    if n_bad:
        out.append(
            Issue(
                "error",
                f"{n_bad}/{n_tot} corners of the geometry box are invalid ({first_msg})",
                ",".join(varying),
            )
        )
    # onset
    onset = onset if onset is not None else load_onset()
    rr = _re_range(space)
    if onset and rr is not None:
        rec = float(onset.get("Re_c_reference", np.nan))
        lo_b = float(onset.get("Re_c_min_over_box", rec))
        hi_b = float(onset.get("Re_c_max_over_box", rec))
        if rr[0] < rec < rr[1]:
            out.append(
                Issue(
                    "warning",
                    f"Re range [{rr[0]:.4g}, {rr[1]:.4g}] straddles Re_c = {rec:.4g}: steady and "
                    "unsteady regimes are mixed (non-smooth response)",
                    "Re",
                )
            )
        elif mode == "steady" and rr[1] > lo_b:
            out.append(
                Issue(
                    "warning",
                    f"steady design reaches Re = {rr[1]:.4g} > min Re_c over the box ({lo_b:.4g})",
                    "Re",
                )
            )
        elif mode == "unsteady" and rr[0] < hi_b:
            out.append(
                Issue(
                    "warning",
                    f"unsteady design reaches Re = {rr[0]:.4g} < max Re_c ({hi_b:.4g})",
                    "Re",
                )
            )
    return out


# ----------------------------------------------------------------------------------------------
# designs
# ----------------------------------------------------------------------------------------------
@dataclass
class DesignRecord:
    """A generated design: physical ``X`` (n_runs, d_full) in run order, unit coords of the varying
    sub-space ``U`` (n_runs, d_var). ``structure`` describes how to unstack Saltelli/Morris."""

    kind: str
    names: list[str]
    varying: list[str]
    X: np.ndarray
    U: np.ndarray
    seed: int
    n: int
    structure: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def n_runs(self) -> int:
        return len(self.X)


def generate_design(
    space: ParameterSpace,
    kind: str,
    n: int,
    seed: int = 0,
    n_restarts: int = 20,
    levels: int = 4,
) -> DesignRecord:
    """MC / LHS (maximin restarts) / Sobol / Saltelli (n (d+2) runs) / Morris (n trajectories,
    n (d+1) runs). Fixed parameters are constant columns."""
    if kind not in DESIGN_KINDS:
        raise ValueError(f"unknown design kind {kind!r}")
    var = varying_names(space)
    if not var:
        raise ValueError("no varying parameter in the space")
    sub = ParameterSpace([space[v] for v in var])
    d = sub.dim
    wl: list[str] = []
    struct: dict[str, Any] = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if kind == "mc":
            _, U = doe.monte_carlo(sub, n, seed, return_unit=True)
        elif kind == "lhs":
            _, U = doe.latin_hypercube(sub, n, seed, n_restarts=n_restarts, return_unit=True)
        elif kind == "sobol":
            _, U = doe.sobol_sequence(sub, n, seed, return_unit=True)
        elif kind == "saltelli":
            des = doe.saltelli_design(sub, n, seed)
            U = np.vstack([des.UA, des.UB, *des.UAB])
            struct = {"n": n, "d": d}
        else:
            mo = doe.morris_design(sub, n, levels=levels, seed=seed, n_candidates=max(n, 4 * n))
            U = mo.U.reshape(-1, d)
            struct = {"r": n, "d": d, "levels": levels}
    wl = [str(w.message) for w in caught]
    Xv = sub.from_unit(U)
    Xf = np.tile(space.nominal_array(), (len(U), 1))
    for j, v in enumerate(var):
        Xf[:, space.names.index(v)] = Xv[:, j]
    return DesignRecord(kind, space.names, var, Xf, U, seed, n, struct, wl)


def params_list(space: ParameterSpace, X: np.ndarray) -> list[dict[str, float]]:
    """Rows of X -> parameter dicts for ``RunnerPool.submit_campaign``."""
    return space.as_dicts(X)


def save_design(rec: DesignRecord, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path.with_suffix(".npz"), X=rec.X, U=rec.U)
    meta = {k: getattr(rec, k) for k in ("kind", "names", "varying", "seed", "n", "structure")}
    path.with_suffix(".json").write_text(json.dumps(meta))
    return path


def load_design(path: str | Path) -> DesignRecord:
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    with np.load(path.with_suffix(".npz")) as z:
        return DesignRecord(
            meta["kind"], meta["names"], meta["varying"], z["X"], z["U"], meta["seed"], meta["n"],
            meta["structure"],
        )  # fmt: skip


# ----------------------------------------------------------------------------------------------
# cost estimate
# ----------------------------------------------------------------------------------------------
# docs/verification/cost.md: median serial wall time per run (s), throughput speed-up vs workers.
COST_PER_RUN = {(0, "steady"): 2.49, (1, "steady"): 6.56, (0, "unsteady"): 26.0}
COST_SPEEDUP = {
    0: ([1, 2, 4, 8, 12, 14], [1.0, 1.98, 3.35, 4.59, 4.31, 4.05]),
    1: ([1, 2, 4, 8, 12, 14], [1.0, 1.58, 2.82, 3.14, 2.98, 2.75]),
}


@dataclass
class CostEstimate:
    n_runs: int
    per_run_s: float
    n_runners: int
    speedup: float
    cpu_s: float
    wall_s: float
    source: str

    def text(self) -> str:
        return (
            f"{self.n_runs} runs x {self.per_run_s:.3g} s / {self.n_runners} runner(s) "
            f"(speed-up {self.speedup:.2f}) = {format_duration(self.wall_s)} wall "
            f"[{self.source}]"
        )


def format_duration(s: float) -> str:
    if s < 90:
        return f"{s:.1f} s"
    if s < 5400:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.2f} h"


def estimate_cost(
    n_runs: int,
    level: int = 0,
    mode: str = "steady",
    n_runners: int = 1,
    per_run_s: float | None = None,
    pilot_times: list[float] | None = None,
) -> CostEstimate:
    """n_runs x per-run cost / effective runners. ``pilot_times`` (measured wall times of a few
    pilot runs) override the stored defaults; ``per_run_s`` overrides both."""
    if per_run_s is not None:
        c, src = float(per_run_s), "user value"
    elif pilot_times:
        c, src = float(np.median(pilot_times)), f"pilot median of {len(pilot_times)}"
    elif (level, mode) in COST_PER_RUN:
        c, src = COST_PER_RUN[(level, mode)], "cost.md"
    else:  # extrapolate: each level costs ~2.6x (L1/L0 steady)
        c = COST_PER_RUN[(0, mode)] * 2.6**level
        src = "extrapolated from cost.md"
    xs, ys = COST_SPEEDUP[0 if level == 0 or mode == "unsteady" else 1]
    n_runners = max(1, int(n_runners))
    sp = float(np.interp(n_runners, xs, ys))
    sp = min(sp, float(n_runners))
    return CostEstimate(n_runs, c, n_runners, sp, n_runs * c, n_runs * c / sp, src)


# ----------------------------------------------------------------------------------------------
# datasets and study directories
# ----------------------------------------------------------------------------------------------
def save_manifest(
    directory: str | Path,
    space: ParameterSpace,
    X: np.ndarray,
    level: int,
    mode: str,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``campaign.json`` next to the Study ``runs/`` so the directory can be re-opened with
    its inputs (run files are matched through the solver ``config_hash`` stored in each run)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "space": space.to_dict(),
        "X": np.asarray(X, float).tolist(),
        "level": level,
        "mode": mode,
        "extra": extra or {},
    }
    p = d / "campaign.json"
    p.write_text(json.dumps(meta))
    return p


def _config_hashes(meta: dict[str, Any]) -> tuple[list[str], list[str]]:
    space = ParameterSpace.from_dict(meta["space"])
    base = DFGConfig().replace(level=meta["level"], mode=meta["mode"], **meta.get("extra", {}))
    hs = []
    for p in space.as_dicts(np.asarray(meta["X"], float)):
        try:
            hs.append(params_to_config(p, base).hash())
        except ValueError:
            hs.append("")
    return space.names, hs


def scan_study_dir(directory: str | Path) -> list[dict[str, Any]]:
    """Lightweight listing of stored runs: [{'run_id', 'status', 'wall_time', 'config_hash'}]."""
    runs = Path(directory) / "runs"
    out = []
    for npz in sorted(runs.glob("*.npz")):
        js = npz.with_suffix(".json")
        if not js.exists():
            continue
        try:
            with np.load(npz) as z:
                status = int(z["status"])
            info = json.loads(js.read_text())
        except (OSError, ValueError, KeyError):
            continue
        out.append(
            {
                "run_id": npz.stem,
                "status": Status(status).name,
                "wall_time": float(info.get("wall_time", np.nan)),
                "config_hash": info.get("config_hash", ""),
            }
        )
    return out


def load_study_dir(directory: str | Path, load_fields: bool = False) -> Dataset:
    """Read-only Dataset from a Study directory. Inputs come from ``campaign.json`` when present
    (matched via config_hash; rows not yet run get status ERROR-free NaN placeholders and are
    skipped); otherwise X has zero columns and only outputs are available."""
    directory = Path(directory)
    runs = directory / "runs"
    files = sorted(runs.glob("*.npz"))
    manifest = directory / "campaign.json"
    names: list[str] = []
    hash_to_x: dict[str, np.ndarray] = {}
    order: dict[str, int] = {}
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        names, hs = _config_hashes(meta)
        Xm = np.asarray(meta["X"], float).reshape(len(hs), len(names))
        for i, h in enumerate(hs):
            if h:
                hash_to_x.setdefault(h, Xm[i])
                order.setdefault(h, i)
    recs: list[tuple[int, str, int, dict[str, float], dict[str, np.ndarray], np.ndarray]] = []
    for k, npz in enumerate(files):
        js = npz.with_suffix(".json")
        if not js.exists():
            continue
        try:
            info = json.loads(js.read_text())
            with np.load(npz) as z:
                st = int(z["status"])
                sc = {f[3:]: float(z[f]) for f in z.files if f.startswith("s__")}
                fl = (
                    {f[3:]: np.array(z[f]) for f in z.files if f.startswith("f__")}
                    if load_fields
                    else {}
                )
        except (OSError, ValueError, KeyError):
            continue
        h = info.get("config_hash", "")
        if hash_to_x and h not in hash_to_x:
            continue
        x = hash_to_x.get(h, np.zeros(0))
        recs.append((order.get(h, k), npz.stem, st, sc, fl, x))
    recs.sort(key=lambda r: r[0])
    n = len(recs)
    X = np.array([r[5] for r in recs]).reshape(n, len(names)) if n else np.zeros((0, len(names)))
    skeys = sorted({k for r in recs for k in r[3]})
    scalars = {k: np.array([r[3].get(k, np.nan) for r in recs]) for k in skeys}
    fields: dict[str, np.ndarray] = {}
    for k in sorted({k for r in recs for k in r[4]}):
        m = next(r[4][k].size for r in recs if k in r[4])
        fields[k] = np.array([r[4].get(k, np.full(m, np.nan)).ravel() for r in recs])
    return Dataset(names, X, np.array([r[2] for r in recs], int), scalars, fields,
                   [r[1] for r in recs])  # fmt: skip


def open_dataset(path: str | Path, load_fields: bool = False) -> Dataset:
    """Open a saved ``Dataset`` (``<path>.npz/.json``) or a Study directory (read-only)."""
    p = Path(path)
    if p.is_dir():
        if (p / "dataset.json").exists():
            return Dataset.load(p / "dataset")
        return load_study_dir(p, load_fields)
    return Dataset.load(p.with_suffix(""))


def filter_status(ds: Dataset, statuses: list[str] | None) -> Dataset:
    """Subset by status names (e.g. ["OK"]); None keeps everything."""
    if not statuses:
        return ds
    want = {int(Status[s]) for s in statuses}
    return ds.subset(np.isin(ds.status, list(want)))


def status_counts(ds: Dataset) -> dict[str, int]:
    """Counts for every Status (zeros included, fixed order) for the status histogram."""
    return {s.name: int((ds.status == int(s)).sum()) for s in Status}


def dataset_columns(ds: Dataset) -> list[str]:
    return [*ds.param_names, *ds.scalars]


def dataset_column(ds: Dataset, name: str) -> np.ndarray:
    if name in ds.param_names:
        return ds.X[:, ds.param_names.index(name)]
    return ds.scalars[name]


def dataset_table(
    ds: Dataset, columns: list[str] | None = None, statuses: list[str] | None = None
) -> tuple[list[str], list[list[Any]]]:
    """Header and rows (run id, status, columns...) for a table view."""
    d = filter_status(ds, statuses)
    cols = columns if columns is not None else dataset_columns(d)
    data = [dataset_column(d, c) for c in cols]
    rows = [
        [d.run_ids[i][:12], Status(int(d.status[i])).name, *[float(c[i]) for c in data]]
        for i in range(len(d))
    ]
    return ["run", "status", *cols], rows


def row_params(ds: Dataset, i: int) -> dict[str, float]:
    """Parameter dict of row ``i`` (for "send row to Case/Results")."""
    return {n: float(v) for n, v in zip(ds.param_names, ds.X[i], strict=True)}


def space_from_dict(d: dict[str, Any] | None) -> ParameterSpace | None:
    return ParameterSpace.from_dict(d) if d else None
