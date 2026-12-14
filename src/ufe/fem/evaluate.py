"""Point evaluation of P1 / P2 finite-element functions and their gradients.

Point location: cKDTree on element centroids (k nearest candidates), then a barycentric test on
the straight P1 triangle (tolerance ``tol``). Points lying in the thin sliver between a straight
chord and a curved (isoparametric) boundary edge are *not* found (values are NaN) -- fine for
probes in the interior. For P2 the reference coordinates start from the affine barycentric guess
and are refined by Newton steps on the isoparametric map.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ufe.fem import basis
from ufe.fem.space import P1Space, P2Space

Space = P1Space | P2Space


class PointEvaluator:
    """Locate points once; evaluate many FE functions at them cheaply."""

    def __init__(self, V: Space, pts: np.ndarray, k: int = 12, tol: float = 1e-10):
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        self.V = V
        mesh = V.mesh
        tri = mesh.triangles
        P = mesh.points[tri]  # (nt, 3, 2)
        tree = cKDTree(P.mean(axis=1))
        k = min(k, tri.shape[0])
        _, cand = tree.query(pts, k=k)
        cand = cand.reshape(pts.shape[0], -1)
        d1, d2 = P[cand, 1] - P[cand, 0], P[cand, 2] - P[cand, 0]
        det = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
        r = pts[:, None, :] - P[cand, 0]
        xi = (r[..., 0] * d2[..., 1] - r[..., 1] * d2[..., 0]) / det
        eta = (d1[..., 0] * r[..., 1] - d1[..., 1] * r[..., 0]) / det
        inside = (xi >= -tol) & (eta >= -tol) & (xi + eta <= 1 + tol)
        found = inside.any(axis=1)
        first = np.argmax(inside, axis=1)
        rows = np.arange(pts.shape[0])
        self.found = found
        self.elem = cand[rows, first]
        self.ref = np.column_stack([xi[rows, first], eta[rows, first]])
        self.pts = pts
        if V.degree == 2:
            G = V.geometry[self.elem]  # (np, 6, 2)
            for _ in range(5):  # Newton refinement on the curved map
                phi = basis.p2_values(self.ref)
                dphi = basis.p2_ref_grads(self.ref)
                xk = np.einsum("pi,pic->pc", phi, G)
                J = np.einsum("pia,pib->pab", G, dphi)
                step = np.linalg.solve(J, (pts - xk)[..., None])[..., 0]
                self.ref = np.where(found[:, None], self.ref + step, self.ref)
            self._phi = basis.p2_values(self.ref)
            self._dphi = basis.p2_ref_grads(self.ref)
            self._G = G
        else:
            self._phi = basis.p1_values(self.ref)
            self._dphi = basis.p1_ref_grads(self.ref)
            self._G = mesh.points[tri[self.elem]]

    def values(self, u: np.ndarray) -> np.ndarray:
        out = np.einsum("pi,pi->p", self._phi, u[self.V.dofs[self.elem]])
        return np.where(self.found, out, np.nan)

    def gradients(self, u: np.ndarray) -> np.ndarray:
        J = np.einsum("pia,pib->pab", self._G, self._dphi)
        JinvT = np.linalg.inv(J).transpose(0, 2, 1)
        gref = np.einsum("pib,pi->pb", self._dphi, u[self.V.dofs[self.elem]])
        out = np.einsum("pab,pb->pa", JinvT, gref)
        return np.where(self.found[:, None], out, np.nan)


def evaluate(V: Space, u: np.ndarray, pts: np.ndarray, grad: bool = False):
    """Values (np,) at points, or ``(values, gradients (np,2))`` if ``grad``; NaN if not found."""
    ev = PointEvaluator(V, pts)
    return (ev.values(u), ev.gradients(u)) if grad else ev.values(u)
