"""DFG channel mesh generator with topology-preserving obstacle morphing.

Domain (Schaefer & Turek 1996, DFG 2D benchmark): channel [0, 2.2] x [0, 0.41], obstacle centred
at (0.2, 0.2). Tags: inflow (x=0)=1, outflow (x=2.2)=2, wall (y=0, y=0.41)=3, obstacle=4.

Reference mesh (circle of diameter 0.1), per level:
* Obstacle O-grid: ``n_layers`` concentric rings of ``n_obs`` points each, staggered by half a
  step on alternate rings, radii growing geometrically so that layer thickness ~ 0.87 x the local
  tangential spacing (near-equilateral triangles, every chord is a Delaunay edge).
* Remaining channel: free points placed with a DistMesh-type force equilibrium (Persson & Strang,
  SIAM Review 46(2), 2004) driven by a size field h(x, y) that is fine near the ring and in the
  wake box [0.2, 1.1] x [0.05, 0.36] and coarser upstream/downstream. Ring and channel-boundary
  points are fixed (boundary points are spaced according to the size field); everything is
  triangulated with ``scipy.spatial.Delaunay`` and triangles inside the obstacle are removed.
* Levels: n_obs = 64, 112, 200 (level 0 ~ 3k triangles, ratio ~ 3 per level); sizes scale ~1/n_obs.
  ``make_reference_mesh(level, size_scale=...)`` multiplies all target sizes (tuning knob).

Morphing (``make_dfg_mesh``): reference obstacle vertex at polar angle phi goes to
``geometry.boundary_point(phi)``; the displacement is extended by ``ufe.mesh.morph``.

Validity box (all combinations are valid on levels 0 and 1; see tests):
radius 0.035-0.065 (circle); yc 0.15-0.25; xc = 0.2 (xc in [0.15, 0.3] accepted); aspect b/a in
[0.5, 2] at fixed area pi*0.05^2; angle in [-pi/4, pi/4]. Rejected with ``MeshInvalidError`` when
the obstacle's wall gap < ``MIN_WALL_GAP`` (0.04), its inflow gap < 0.05, an inverted triangle
appears, or the minimum triangle quality falls below ``MIN_QUALITY`` (0.12).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.spatial import Delaunay

from ufe.mesh.core import Mesh
from ufe.mesh.morph import MorphOperator

LX, LY = 2.2, 0.41
XC0, YC0, R0 = 0.2, 0.2, 0.05
TAGS = {"inflow": 1, "outflow": 2, "wall": 3, "obstacle": 4}
MIN_QUALITY = 0.12
MIN_WALL_GAP = 0.04
MIN_INFLOW_GAP = 0.05
_N_OBS = (64, 112, 200)
MORPH_STEPS = 4


class MeshInvalidError(ValueError):
    """Raised when a morphed mesh/geometry is invalid (inversion, poor quality, outside the box)."""


@dataclass(frozen=True)
class ObstacleGeometry:
    """Ellipse with semi-axes a, b along the local axes rotated by ``angle`` (radians)."""

    xc: float = XC0
    yc: float = YC0
    a: float = R0
    b: float = R0
    angle: float = 0.0

    def _rot(self) -> np.ndarray:
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.array([[c, -s], [s, c]])

    def boundary_point(self, t: np.ndarray | float) -> np.ndarray:
        """Point(s) at parametric angle t (shape (..., 2))."""
        t = np.asarray(t, dtype=float)
        loc = np.stack([self.a * np.cos(t), self.b * np.sin(t)], axis=-1)
        return loc @ self._rot().T + np.array([self.xc, self.yc])

    def projector(self, points: np.ndarray) -> np.ndarray:
        """Map points to the ellipse by parametric-angle projection in the local frame."""
        q = (np.asarray(points, dtype=float) - np.array([self.xc, self.yc])) @ self._rot()
        t = np.arctan2(q[:, 1] / self.b, q[:, 0] / self.a)
        return self.boundary_point(t)

    def y_extent(self) -> float:
        """Half-height of the ellipse in y."""
        return float(np.hypot(self.a * np.sin(self.angle), self.b * np.cos(self.angle)))

    def x_extent(self) -> float:
        """Half-width of the ellipse in x."""
        return float(np.hypot(self.a * np.cos(self.angle), self.b * np.sin(self.angle)))


def _size_field(p: np.ndarray, hr: float, r_out: float, s: float) -> np.ndarray:
    """Target edge length at points p (hr = size at ring outer edge)."""
    d = np.maximum(np.linalg.norm(p - [XC0, YC0], axis=1) - r_out, 0.0)
    h_near = hr + 0.3 * d
    dx = np.maximum(np.maximum(0.2 - p[:, 0], p[:, 0] - 1.1), 0.0)
    dy = np.maximum(np.maximum(0.05 - p[:, 1], p[:, 1] - 0.36), 0.0)
    h_wake = 3.0 * hr + 0.3 * np.hypot(dx, dy)
    return np.minimum(np.minimum(h_near, h_wake), 0.075 / s)


def _line_points(f, lo: float, hi: float) -> np.ndarray:
    """Points on [lo, hi] spaced according to size function f (vectorised), both ends included."""
    x = np.linspace(lo, hi, 4001)
    cum = np.concatenate([[0], np.cumsum(0.5 * (1 / f(x[1:]) + 1 / f(x[:-1])) * np.diff(x))])
    n = max(int(round(cum[-1])), 1)
    return np.interp(np.linspace(0, cum[-1], n + 1), cum, x)


def _tri_filter(pts: np.ndarray, r0: float) -> np.ndarray:
    tri = Delaunay(pts).simplices
    cen = pts[tri].mean(axis=1)
    keep = np.linalg.norm(cen - [XC0, YC0], axis=1) > r0
    tri = tri[keep]
    p = pts[tri]
    a = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (
        p[:, 2, 0] - p[:, 0, 0]
    )
    tri = tri[np.abs(a) > 1e-14]
    p = pts[tri]
    a = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (
        p[:, 2, 0] - p[:, 0, 0]
    )
    flip = a < 0
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri


@cache
def _build_reference(level: int, size_scale: float) -> Mesh:
    n = _N_OBS[level]
    s = n / 64.0 / size_scale
    n_layers = (6, 8, 10)[level]
    gr = 1.0 + 0.87 * 2 * np.pi / n
    radii = R0 * gr ** np.arange(n_layers)
    r_out = float(radii[-1])
    hr = 0.87 * 2 * np.pi * r_out / n * 1.15
    th = 2 * np.pi * np.arange(n) / n
    ring = []
    for k, r in enumerate(radii):
        t = th + (np.pi / n if k % 2 else 0.0)
        ring.append(np.stack([XC0 + r * np.cos(t), YC0 + r * np.sin(t)], axis=1))
    ring_pts = np.concatenate(ring)

    def hf(p: np.ndarray) -> np.ndarray:
        return _size_field(p, hr, r_out, s)

    # boundary points; rows alternate so that y=0 and y=LY are included
    xb = _line_points(lambda x: hf(np.stack([x, np.zeros_like(x)], 1)), 0.0, LX)
    xt = _line_points(lambda x: hf(np.stack([x, np.full_like(x, LY)], 1)), 0.0, LX)
    yl = _line_points(lambda y: hf(np.stack([np.zeros_like(y), y], 1)), 0.0, LY)
    yr = _line_points(lambda y: hf(np.stack([np.full_like(y, LX), y], 1)), 0.0, LY)
    bottom = np.stack([xb, np.zeros_like(xb)], 1)
    top = np.stack([xt, np.full_like(xt, LY)], 1)
    left = np.stack([np.zeros_like(yl[1:-1]), yl[1:-1]], 1)
    right = np.stack([np.full_like(yr[1:-1], LX), yr[1:-1]], 1)
    bpts = np.concatenate([bottom, top, left, right])

    # initial free points: hex lattice with rejection by size field
    hmin = float(hf(np.array([[XC0 + r_out, YC0]]))[0])
    dx = hmin
    dy = dx * np.sqrt(3) / 2
    xs = np.arange(0, LX + dx, dx)
    ys = np.arange(0, LY + dy, dy)
    gx, gy = np.meshgrid(xs, ys)
    gx[1::2] += dx / 2
    cand = np.stack([gx.ravel(), gy.ravel()], 1)
    hc = hf(cand)
    rng = np.random.default_rng(12345)
    keep = rng.random(len(cand)) < (hmin / hc) ** 2
    keep &= (cand[:, 0] > 0.3 * hc) & (cand[:, 0] < LX - 0.3 * hc)
    keep &= (cand[:, 1] > 0.3 * hc) & (cand[:, 1] < LY - 0.3 * hc)
    keep &= np.linalg.norm(cand - [XC0, YC0], axis=1) > r_out + 0.6 * hc
    free = cand[keep]

    n_fix = len(ring_pts) + len(bpts)
    pts = np.concatenate([ring_pts, bpts, free])
    nfixed_total = n_fix
    tri = _tri_filter(pts, R0)
    p_ref = pts.copy()
    for it in range(150):
        move = np.max(np.linalg.norm(pts[nfixed_total:] - p_ref[nfixed_total:], axis=1) / hmin)
        if it == 0 or move > 0.25:
            tri = _tri_filter(pts, R0)
            p_ref = pts.copy()
        e = np.unique(np.sort(tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0)
        vec = pts[e[:, 0]] - pts[e[:, 1]]
        ln = np.linalg.norm(vec, axis=1)
        hb = hf(0.5 * (pts[e[:, 0]] + pts[e[:, 1]]))
        l0 = hb * 1.15 * np.sqrt(np.sum(ln**2) / np.sum(hb**2))
        fmag = np.maximum(l0 - ln, 0.0)
        fv = (fmag / ln)[:, None] * vec
        force = np.zeros_like(pts)
        np.add.at(force, e[:, 0], fv)
        np.add.at(force, e[:, 1], -fv)
        dp = 0.2 * force[nfixed_total:]
        pts[nfixed_total:] += dp
        q = pts[nfixed_total:]
        hq = hf(q)
        q[:, 0] = np.clip(q[:, 0], 0.4 * hq, LX - 0.4 * hq)
        q[:, 1] = np.clip(q[:, 1], 0.4 * hq, LY - 0.4 * hq)
        rv = q - [XC0, YC0]
        rr = np.linalg.norm(rv, axis=1)
        rmin = r_out + 0.5 * hq
        bad = rr < rmin
        q[bad] = [XC0, YC0] + rv[bad] / rr[bad, None] * rmin[bad, None]
        if np.max(np.linalg.norm(dp, axis=1) / hq) < 2e-3:
            break
    tri = _tri_filter(pts, R0)

    # boundary edges: ordered chains along each boundary
    nr = len(ring_pts)
    obs = np.arange(n)
    obs_e = np.stack([obs, np.roll(obs, -1)], 1)
    off = nr
    bot_i = off + np.arange(len(bottom))
    off += len(bottom)
    top_i = off + np.arange(len(top))
    off += len(top)
    left_i = off + np.arange(len(left))
    off += len(left)
    right_i = off + np.arange(len(right))
    ch = lambda idx: np.stack([idx[:-1], idx[1:]], 1)  # noqa: E731
    left_chain = np.concatenate([[bot_i[0]], left_i, [top_i[0]]])
    right_chain = np.concatenate([[bot_i[-1]], right_i, [top_i[-1]]])
    edges = [obs_e, ch(left_chain), ch(right_chain), ch(bot_i), ch(top_i)]
    tags = [TAGS["obstacle"], TAGS["inflow"], TAGS["outflow"], TAGS["wall"], TAGS["wall"]]
    be = np.concatenate(edges).astype(np.int64)
    bt = np.concatenate([np.full(len(x), t) for x, t in zip(edges, tags, strict=True)])

    # drop unused vertices (none expected), keep order
    mesh = Mesh(
        points=pts,
        triangles=tri.astype(np.int64),
        boundary_edges=be,
        boundary_tags=bt.astype(np.int64),
        tag_names=dict(TAGS),
        curves={TAGS["obstacle"]: ObstacleGeometry().projector},
    )
    mesh.validate()
    for arr in (mesh.points, mesh.triangles, mesh.boundary_edges, mesh.boundary_tags):
        arr.flags.writeable = False
    return mesh


def make_reference_mesh(level: int, size_scale: float = 1.0) -> Mesh:
    """Reference (circle, d=0.1) DFG mesh at refinement ``level`` in {0, 1, 2}; cached.

    ``size_scale`` > 1 coarsens all target sizes (tuning knob; 1.0 is the nominal mesh).
    The returned object is shared (read-only arrays); do not mutate it.
    """
    if level not in (0, 1, 2):
        raise ValueError("level must be 0, 1 or 2")
    return _build_reference(int(level), float(size_scale))


def check_geometry(geometry: ObstacleGeometry) -> None:
    """Raise MeshInvalidError if the obstacle leaves the documented validity box."""
    g = geometry
    if min(g.a, g.b) <= 0:
        raise MeshInvalidError("non-positive semi-axis")
    gap = min(g.yc - g.y_extent(), LY - g.yc - g.y_extent())
    if gap < MIN_WALL_GAP:
        raise MeshInvalidError(f"obstacle too close to a wall (gap {gap:.4f} < {MIN_WALL_GAP})")
    if g.xc - g.x_extent() < MIN_INFLOW_GAP:
        raise MeshInvalidError("obstacle too close to the inflow boundary")
    if g.xc + g.x_extent() > 0.5:
        raise MeshInvalidError("obstacle outside the validity box (x)")


def make_dfg_mesh(
    level: int, geometry: ObstacleGeometry | None = None, size_scale: float = 1.0
) -> Mesh:
    """Reference mesh morphed to ``geometry`` with identical topology (new Mesh each call)."""
    ref = make_reference_mesh(level, size_scale)
    geom = geometry if geometry is not None else ObstacleGeometry()
    check_geometry(geom)
    mov = ref.vertices_with_tag("obstacle")
    rel = ref.points[mov] - [XC0, YC0]
    target = geom.boundary_point(np.arctan2(rel[:, 1], rel[:, 0]))
    pts = ref.points.copy()
    start = pts[mov].copy()
    cur = Mesh(pts, ref.triangles, ref.boundary_edges, ref.boundary_tags, dict(ref.tag_names))
    for k in range(1, MORPH_STEPS + 1):  # incremental: re-linearise on the current mesh
        op = MorphOperator(cur)
        goal = start + (target - start) * (k / MORPH_STEPS)
        pts = cur.points + op.displacement(goal - cur.points[mov])
        pts[mov] = goal
        cur = Mesh(pts, ref.triangles, ref.boundary_edges, ref.boundary_tags, dict(ref.tag_names))
        if np.any(cur.signed_areas() <= 0):
            raise MeshInvalidError("morphed mesh has inverted or degenerate triangles")
    mesh = Mesh(
        points=pts,
        triangles=ref.triangles.copy(),
        boundary_edges=ref.boundary_edges.copy(),
        boundary_tags=ref.boundary_tags.copy(),
        tag_names=dict(ref.tag_names),
        curves={TAGS["obstacle"]: geom.projector},
    )
    from ufe.mesh.quality import triangle_quality

    q = triangle_quality(mesh)
    if not np.all(np.isfinite(q)) or q.min() <= 0:
        raise MeshInvalidError("morphed mesh has inverted or degenerate triangles")
    if q.min() < MIN_QUALITY:
        raise MeshInvalidError(f"morphed mesh quality {q.min():.3f} < {MIN_QUALITY}")
    return mesh
