"""Simple test meshes: structured unit square, disk and annulus with exact circle projectors."""

from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay

from ufe.mesh.core import Mesh


def _boundary_edges(tri: np.ndarray) -> np.ndarray:
    e = tri[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    s = np.sort(e, axis=1)
    _, inv, cnt = np.unique(s, axis=0, return_inverse=True, return_counts=True)
    return e[cnt[inv.ravel()] == 1]


def _ccw(points: np.ndarray, tri: np.ndarray) -> np.ndarray:
    p = points[tri]
    a = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (
        p[:, 2, 0] - p[:, 0, 0]
    )
    out = tri.copy()
    neg = a < 0
    out[neg] = tri[neg][:, [0, 2, 1]]
    return out


def unit_square(n: int) -> Mesh:
    """Structured n x n squares, each split in two CCW triangles. Tags bottom/right/top/left."""
    xs = np.linspace(0.0, 1.0, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel()])
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]
    tri = np.concatenate(
        [
            np.column_stack([a.ravel(), b.ravel(), c.ravel()]),
            np.column_stack([a.ravel(), c.ravel(), d.ravel()]),
        ]
    )
    be = _boundary_edges(tri)
    mid = 0.5 * (pts[be[:, 0]] + pts[be[:, 1]])
    tags = np.where(
        mid[:, 1] < 1e-12,
        1,
        np.where(mid[:, 0] > 1 - 1e-12, 2, np.where(mid[:, 1] > 1 - 1e-12, 3, 4)),
    )
    names = {"bottom": 1, "right": 2, "top": 3, "left": 4}
    return Mesh(pts, tri.astype(np.int64), be.astype(np.int64), tags.astype(np.int64), names)


def _circle_projector(center: tuple[float, float], radius: float):
    c = np.asarray(center, dtype=float)

    def proj(p: np.ndarray) -> np.ndarray:
        d = p - c
        return c + radius * d / np.linalg.norm(d, axis=1, keepdims=True)

    return proj


def _ring_mesh(r_in: float, r_out: float, n: int, centre_point: bool, center=(0.0, 0.0)):
    """Rings of points with ~uniform spacing h = (r_out - r_in) / n, Delaunay triangulated."""
    c = np.asarray(center)
    h = (r_out - r_in) / n
    pts = [c[None, :]] if centre_point else []
    radii = r_in + h * np.arange(0 if not centre_point else 1, n + 1)
    ring_of = [np.array([-1])] if centre_point else []
    for k, r in enumerate(radii):
        m = max(6, int(round(2 * np.pi * r / h))) if not centre_point else 6 * (k + 1)
        th = 2 * np.pi * (np.arange(m) + 0.5 * (k % 2)) / m
        pts.append(c + r * np.column_stack([np.cos(th), np.sin(th)]))
        ring_of.append(np.full(m, k))
    P = np.vstack(pts)
    ring = np.concatenate(ring_of)
    tri = Delaunay(P).simplices
    if not centre_point:  # drop triangles filling the hole (all three vertices on inner ring)
        tri = tri[~np.all(ring[tri] == 0, axis=1)]
    tri = _ccw(P, tri).astype(np.int64)
    be = _boundary_edges(tri)
    return P, tri, be, ring


def disk(n: int, radius: float = 1.0, center: tuple[float, float] = (0.0, 0.0)) -> Mesh:
    """Disk: centre point plus rings of 6k points; tag ``circle`` with exact projector."""
    P, tri, be, _ = _ring_mesh(0.0, radius, n, True, center)
    tags = np.ones(be.shape[0], dtype=np.int64)
    return Mesh(
        P, tri, be.astype(np.int64), tags, {"circle": 1}, {1: _circle_projector(center, radius)}
    )


def annulus(
    n: int, r_inner: float = 0.5, r_outer: float = 1.0, center: tuple[float, float] = (0.0, 0.0)
) -> Mesh:
    """Annulus with ``n`` radial layers; tags ``inner`` (1) and ``outer`` (2), exact projectors."""
    P, tri, be, _ = _ring_mesh(r_inner, r_outer, n, False, center)
    rad = np.linalg.norm(P[be].mean(axis=1) - np.asarray(center), axis=1)
    tags = np.where(rad < 0.5 * (r_inner + r_outer), 1, 2).astype(np.int64)
    return Mesh(
        P,
        tri,
        be.astype(np.int64),
        tags,
        {"inner": 1, "outer": 2},
        {1: _circle_projector(center, r_inner), 2: _circle_projector(center, r_outer)},
    )
