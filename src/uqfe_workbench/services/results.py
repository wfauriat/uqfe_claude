"""Result extraction for plotting: P2 -> refined-P1 triangulation, fields, profiles, QoI table.

P2 data live on isoparametric triangles with 6 nodes (3 vertices, 3 edge nodes; the edge nodes of
obstacle edges lie on the exact curve). Each P2 triangle is split into 4 sub-triangles using these
nodes, so the drawn mesh follows the curved obstacle boundary and the plotted P1 interpolant
reproduces the P2 nodal values exactly at all nodes (Zienkiewicz-style sub-division of quadratic
elements for contouring). P1 data (pressure, vorticity) are given at the vertices; values at the
edge nodes are the P1 interpolation (mean of the two end vertices).

QoI reference intervals: Schaefer & Turek (1996), "Benchmark computations of laminar flow around a
cylinder", Notes Numer. Fluid Mech. 52, 547-566 (DFG 2D-1: Re = 20 steady; DFG 2D-2: Re = 100
periodic), as tabulated in ``docs/VERIFICATION.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, NamedTuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from ufe.fem import assembly
from ufe.fem.evaluate import PointEvaluator
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.dfg import ObstacleGeometry, make_dfg_mesh
from ufe_uq import fields as ufe_fields
from uqfe_workbench.services import case as case_mod

CHANNEL = (0.0, 0.0, 2.2, 0.41)
P2_FIELDS = set(ufe_fields.P2_FIELDS)
P1_FIELDS = set(ufe_fields.P1_FIELDS)
FIELD_LABELS = {
    "u_x": "u_x", "u_y": "u_y", "speed": "|u|", "p": "pressure", "vorticity": "vorticity",
    "u_x_mean": "mean u_x", "u_y_mean": "mean u_y", "p_mean": "mean pressure",
    "u_rms": "RMS velocity fluctuation", "p_rms": "RMS pressure fluctuation",
    "v_h1_amp": "first-harmonic amplitude of u_y",
}  # fmt: skip
_ORDER = ["speed", "u_x", "u_y", "p", "vorticity", "u_x_mean", "u_y_mean", "p_mean", "u_rms",
          "p_rms", "v_h1_amp"]  # fmt: skip
_ALIAS = {"u_x": "u_x_mean", "u_y": "u_y_mean", "p": "p_mean"}  # steady name -> unsteady record


def geometry_of(geometry_params: dict[str, float] | ObstacleGeometry | None) -> ObstacleGeometry:
    """ObstacleGeometry from ``{"xc","yc","a","b","angle"}`` (or radius/aspect) or itself."""
    if geometry_params is None:
        return ObstacleGeometry()
    if isinstance(geometry_params, ObstacleGeometry):
        return geometry_params
    g = dict(geometry_params)
    if "a" not in g and ("radius" in g or "aspect" in g):
        cfg = case_mod.params_to_config(
            {k: v for k, v in g.items() if k in ("radius", "aspect", "xc", "yc", "angle")},
            case_mod.DFGConfig(),
        )
        return cfg.geometry()
    return ObstacleGeometry(**{k: float(g[k]) for k in ("xc", "yc", "a", "b", "angle") if k in g})


@lru_cache(maxsize=6)
def _spaces_cached(level: int, key: tuple[float, ...]) -> tuple[P2Space, P1Space]:
    V = P2Space(make_dfg_mesh(level, ObstacleGeometry(*key)))
    return V, P1Space(V)


def spaces(level: int, geometry_params: Any = None) -> tuple[P2Space, P1Space]:
    """Cached (P2, P1) spaces of the morphed mesh of a level/geometry."""
    g = geometry_of(geometry_params)
    return _spaces_cached(int(level), (g.xc, g.yc, g.a, g.b, g.angle))


@dataclass
class RefinedTriangulation:
    """Sub-triangulation of a P2 mesh (nodes = P2 nodes, 4 sub-triangles per element)."""

    x: np.ndarray
    y: np.ndarray
    triangles: np.ndarray  # (4 nt, 3) into the P2 node numbering
    n_vertices: int
    edges: np.ndarray  # (ne, 2) vertex pairs of the P2 edge nodes (node id = n_vertices + k)
    geometry: ObstacleGeometry

    @property
    def nodes(self) -> np.ndarray:
        return np.column_stack([self.x, self.y])

    def to_nodes(self, values: np.ndarray, kind: str) -> np.ndarray:
        """Values at all P2 nodes: P2 data as is, P1 (vertex) data interpolated to edge nodes."""
        v = np.asarray(values, float)
        if kind == "P2":
            if v.shape[0] != self.x.shape[0]:
                raise ValueError("P2 field length does not match the mesh")
            return v
        if v.shape[0] != self.n_vertices:
            raise ValueError("P1 field length does not match the mesh")
        return np.concatenate([v, 0.5 * (v[self.edges[:, 0]] + v[self.edges[:, 1]])])

    def triangulation(self) -> Any:
        """``matplotlib.tri.Triangulation`` (figure-free, Agg-safe)."""
        from matplotlib.tri import Triangulation

        return Triangulation(self.x, self.y, self.triangles)

    def inside_obstacle(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        g = self.geometry
        c, s = np.cos(g.angle), np.sin(g.angle)
        dx, dy = np.asarray(x) - g.xc, np.asarray(y) - g.yc
        u, v = c * dx + s * dy, -s * dx + c * dy
        return (u / g.a) ** 2 + (v / g.b) ** 2 < 1.0


def refined_triangulation(level: int, geometry_params: Any = None) -> RefinedTriangulation:
    """Split each P2 triangle of the morphed mesh into 4 (see module docstring)."""
    V, _ = spaces(level, geometry_params)
    d = V.dofs  # (nt, 6): v0 v1 v2, e0 (v1v2), e1 (v2v0), e2 (v0v1)
    tri = np.concatenate(
        [d[:, [0, 5, 4]], d[:, [1, 3, 5]], d[:, [2, 4, 3]], d[:, [3, 4, 5]]], axis=0
    )
    return RefinedTriangulation(
        V.nodes[:, 0].copy(), V.nodes[:, 1].copy(), tri, V.mesh.n_vertices, V.edges.copy(),
        geometry_of(geometry_params),
    )  # fmt: skip


# -- fields --------------------------------------------------------------------------------
def _resolve(record: Any, name: str) -> str:
    if name in record.fields:
        return name
    if name in _ALIAS and _ALIAS[name] in record.fields:
        return _ALIAS[name]
    if name == "speed" and ("u_x" in record.fields or "u_x_mean" in record.fields):
        return "speed"
    if name == "vorticity":
        return "vorticity"
    raise KeyError(f"field {name!r} not in record (have {sorted(record.fields)})")


def field_kind(name: str) -> str:
    return ufe_fields.field_kind(name)


def field_names(record: Any) -> list[str]:
    """Plottable fields of a record in display order (speed first)."""
    have = set(record.fields)
    if not have:
        return []
    if "u_x" in have or "u_x_mean" in have:
        have |= {"speed", "vorticity"}
    return [n for n in _ORDER if n in have] + sorted(have - set(_ORDER))


def _velocity(record: Any) -> tuple[np.ndarray, np.ndarray]:
    f = record.fields
    return (f["u_x"], f["u_y"]) if "u_x" in f else (f["u_x_mean"], f["u_y_mean"])


def compute_vorticity(
    level: int, geometry_params: Any, ux: np.ndarray, uy: np.ndarray
) -> np.ndarray:
    """P1 vorticity dv/dx - du/dy (L2 projection, ``ufe_uq.fields.vorticity``)."""
    V, Q = spaces(level, geometry_params)
    return ufe_fields.vorticity(V, Q, np.asarray(ux, float), np.asarray(uy, float))


def get_field(record: Any, name: str) -> np.ndarray:
    """Nodal array of a field (P2 nodes or P1 vertices, see :func:`field_kind`).

    Steady names (u_x, u_y, p) are aliased to the unsteady mean fields for unsteady records;
    ``speed``/``vorticity`` are derived when absent.
    """
    key = _resolve(record, name)
    if key in record.fields:
        return np.asarray(record.fields[key], float)
    ux, uy = _velocity(record)
    if key == "speed":
        return np.hypot(ux, uy)
    return compute_vorticity(record.level, record.geometry_params(), ux, uy)


def field_on_mesh(record: Any, name: str) -> tuple[RefinedTriangulation, np.ndarray]:
    """(refined triangulation, values at its nodes) ready for ``plot_field``."""
    key = _resolve(record, name)
    rt = refined_triangulation(record.level, record.geometry_params())
    return rt, rt.to_nodes(get_field(record, name), field_kind(key))


def _evaluator_values(record: Any, name: str, pts: np.ndarray) -> np.ndarray:
    V, Q = spaces(record.level, record.geometry_params())
    key = _resolve(record, name)
    space = V if field_kind(key) == "P2" else Q
    return PointEvaluator(space, pts).values(get_field(record, name))


def line_profile(
    record: Any, name: str, p0: tuple[float, float], p1: tuple[float, float], n: int = 200
) -> tuple[np.ndarray, np.ndarray]:
    """Field values at ``n`` points on the segment p0 -> p1: ``(s, values)``, s = distance from
    p0; NaN where the point is outside the fluid domain (e.g. inside the obstacle)."""
    t = np.linspace(0.0, 1.0, int(n))
    p0a, p1a = np.asarray(p0, float), np.asarray(p1, float)
    pts = p0a[None, :] + t[:, None] * (p1a - p0a)[None, :]
    vals = _evaluator_values(record, name, pts)
    rt = refined_triangulation(record.level, record.geometry_params())
    vals = np.where(rt.inside_obstacle(pts[:, 0], pts[:, 1]), np.nan, vals)
    return t * float(np.linalg.norm(p1a - p0a)), vals


def streamline_grid(
    record: Any, nx: int = 220, ny: int = 60, box: tuple[float, float, float, float] | None = None
) -> dict[str, np.ndarray]:
    """Velocity on a regular grid (``ufe.fem.evaluate``): keys x (nx,), y (ny,), u, v (ny, nx);
    NaN inside the obstacle (and wherever a point is not located)."""
    x0, y0, x1, y1 = box or CHANNEL
    x, y = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    X, Y = np.meshgrid(x, y)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    V, _ = spaces(record.level, record.geometry_params())
    ux, uy = _velocity(record)
    ev = PointEvaluator(V, pts)
    u, v = ev.values(ux), ev.values(uy)
    rt = refined_triangulation(record.level, record.geometry_params())
    inside = rt.inside_obstacle(pts[:, 0], pts[:, 1])
    u, v = np.where(inside, np.nan, u), np.where(inside, np.nan, v)
    return {"x": x, "y": y, "u": u.reshape(ny, nx), "v": v.reshape(ny, nx)}


# -- QoI table -----------------------------------------------------------------------------
DFG_REFERENCE: dict[str, dict[str, tuple[float, float]]] = {
    "DFG 2D-1": {
        "C_D": (5.57, 5.59), "C_L": (0.0104, 0.0110), "dp": (0.1172, 0.1176),
        "L_a": (0.0842, 0.0852),
    },
    "DFG 2D-2": {
        "C_D_max": (3.22, 3.24), "C_L_max": (0.99, 1.01), "St": (0.295, 0.305),
        "dp_half": (2.46, 2.50),
    },
}  # fmt: skip
REFERENCE_CITATION = "Schaefer & Turek (1996), Notes Numer. Fluid Mech. 52, 547-566"


def qoi_table(record: Any) -> list[dict[str, Any]]:
    """Rows ``{"name", "value", "lo", "hi", "ok"}`` for every scalar of an OK record; ``lo/hi/ok``
    are None unless the case is a DFG preset (reference intervals, pass = inside)."""
    if not record.ok:
        return []
    preset = case_mod.match_preset(record.config, record.mode) if record.config else None
    ref = DFG_REFERENCE.get(preset or "", {})
    names = [k for k in ref if k in record.scalars] + [k for k in record.scalars if k not in ref]
    rows = []
    for k in names:
        v = float(record.scalars[k])
        lo, hi = ref.get(k, (None, None))
        ok = None if lo is None else bool(lo <= v <= hi)
        rows.append({"name": k, "value": v, "lo": lo, "hi": hi, "ok": ok, "preset": preset})
    return rows


def history_window(record: Any) -> tuple[float, float] | None:
    """Measurement window [t_final - K T, t_final] of an unsteady record (None if not periodic)."""
    T = float(record.info.get("period", 0.0) or 0.0)
    t_end = float(record.info.get("t_final", np.nan))
    if T <= 0 or not np.isfinite(t_end):
        return None
    K = float(record.config.get("extra", {}).get("K", 4)) if record.config else 4.0
    return max(t_end - K * T, 0.0), t_end


# -- snapshot frames (animation) --------------------------------------------------------------
class SnapshotFrames(NamedTuple):
    """Frames of one field on the refined-triangulation nodes, with fixed colour limits."""

    t: np.ndarray  # (n,)
    frames: np.ndarray  # (n, n_nodes) float32
    vmin: float
    vmax: float


SNAPSHOT_FIELDS = ("speed", "u_x", "u_y", "p", "vorticity")


def has_snapshots(record: Any) -> bool:
    s = getattr(record, "snapshots", None)
    return bool(s) and "u" in s and len(s["t"]) > 0


@lru_cache(maxsize=4)
def _vorticity_operator(level: int, key: tuple[float, ...]):
    """Sparse B (nQ, 2 N) with ``rhs = B @ [u_x; u_y]`` of the L2 projection of dv/dx - du/dy
    (same weak form as ``ufe_uq.fields.vorticity``) and the factorised P1 mass matrix."""
    V, Q = _spaces_cached(level, key)
    q = V.quad(6)
    g, N = q.g2, V.ndofs
    cx = -np.einsum("tq,qi,tqj->tij", q.wdet, q.phi1, g[..., 1])  # on u_x dofs
    cy = np.einsum("tq,qi,tqj->tij", q.wdet, q.phi1, g[..., 0])  # on u_y dofs
    rows = np.broadcast_to(Q.dofs[:, :, None], cx.shape).ravel()
    cols = np.broadcast_to(V.dofs[:, None, :], cx.shape).ravel()
    B = coo_matrix(
        (np.concatenate([cx.ravel(), cy.ravel()]),
         (np.concatenate([rows, rows]), np.concatenate([cols, cols + N]))),
        shape=(Q.ndofs, 2 * N),
    ).tocsr()  # fmt: skip
    return B, splu(assembly.mass(Q).tocsc())


def snapshot_frames(record: Any, field: str, lim_pct: float = 99.5) -> SnapshotFrames:
    """All frames of ``field`` (speed, u_x, u_y, p, vorticity) on the refined-triangulation nodes,
    computed vectorised for the whole stack (vorticity: one sparse product plus one batched solve).
    Colour limits are fixed over all frames (``lim_pct`` percentile of |value|; symmetric about 0
    for u_y and vorticity)."""
    if not has_snapshots(record):
        raise ValueError("record has no snapshots (enable 'Record snapshots' for an unsteady run)")
    sn = record.snapshots
    g = geometry_of(record.geometry_params())
    rt = refined_triangulation(record.level, g)
    key = (g.xc, g.yc, g.a, g.b, g.angle)
    u, p = np.asarray(sn["u"]), np.asarray(sn["p"])
    N = rt.x.shape[0]
    ux, uy = u[:, :N], u[:, N:]

    def to_nodes_p1(v: np.ndarray) -> np.ndarray:
        return np.concatenate([v, 0.5 * (v[:, rt.edges[:, 0]] + v[:, rt.edges[:, 1]])], axis=1)

    if field == "speed":
        fr = np.hypot(ux, uy)
    elif field == "u_x":
        fr = ux
    elif field == "u_y":
        fr = uy
    elif field == "p":
        fr = to_nodes_p1(p)
    elif field == "vorticity":
        B, lu = _vorticity_operator(int(record.level), key)
        w = lu.solve(np.ascontiguousarray(B @ u.astype(float).T))  # (nQ, n)
        fr = to_nodes_p1(w.T)
    else:
        raise KeyError(f"snapshot field {field!r} not in {SNAPSHOT_FIELDS}")
    fr = np.ascontiguousarray(fr, dtype=np.float32)
    if field in ("u_y", "vorticity"):
        m = float(np.percentile(np.abs(fr), lim_pct)) or 1.0
        lo, hi = -m, m
    else:
        lo, hi = (float(np.percentile(fr, 100 - lim_pct)), float(np.percentile(fr, lim_pct)))
        if hi <= lo:
            hi = lo + 1e-12
    return SnapshotFrames(np.asarray(sn["t"], float), fr, lo, hi)


def obstacle_outline(record: Any, n: int = 120) -> np.ndarray:
    """(n, 2) polygon of the obstacle of a record (ellipse of its geometry)."""
    g = geometry_of(record.geometry_params())
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s = np.cos(g.angle), np.sin(g.angle)
    x, y = g.a * np.cos(a), g.b * np.sin(a)
    return np.column_stack([g.xc + c * x - s * y, g.yc + s * x + c * y])
