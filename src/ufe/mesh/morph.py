"""Topology-preserving mesh morphing by a P1 weighted Laplace extension.

Given a mesh and new positions of the vertices of one boundary tag (the obstacle), the displacement
is extended into the domain by solving, for each coordinate, the weighted Laplace problem
``sum_e (1/A_e) K_e d = 0`` (P1 stiffness ``K_e`` scaled by the inverse element area, so small
elements near the obstacle are stiff and move almost rigidly; cf. Stein, Tezduyar & Benney 2003,
"Mesh moving techniques for fluid-structure interactions with large displacements") with zero
displacement on all other boundary tags. The operator is assembled and factorised on the mesh
it is given (the DFG generator morphs incrementally in a few steps, re-linearising on the
current mesh each time; ~50 ms at level 0).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from ufe.mesh.core import Mesh


class MorphOperator:
    """Linear map from obstacle-vertex displacements to the displacement of every vertex."""

    def __init__(self, mesh: Mesh, moving_tag: str = "obstacle") -> None:
        self.mesh = mesh
        nv = mesh.n_vertices
        tri = mesh.triangles
        p = mesh.points[tri]
        area = mesh.signed_areas()
        # P1 gradients: b_i = y_j - y_k, c_i = x_k - x_j (cyclic)
        b = np.stack([p[:, 1, 1] - p[:, 2, 1], p[:, 2, 1] - p[:, 0, 1], p[:, 0, 1] - p[:, 1, 1]], 1)
        c = np.stack([p[:, 2, 0] - p[:, 1, 0], p[:, 0, 0] - p[:, 2, 0], p[:, 1, 0] - p[:, 0, 0]], 1)
        ke = (b[:, :, None] * b[:, None, :] + c[:, :, None] * c[:, None, :]) / (4 * area)[
            :, None, None
        ]
        ke = ke / area[:, None, None]
        rows = np.repeat(tri, 3, axis=1).ravel()
        cols = np.tile(tri, (1, 3)).ravel()
        k = sp.coo_matrix((ke.ravel(), (rows, cols)), shape=(nv, nv)).tocsr()

        self.moving = mesh.vertices_with_tag(moving_tag)
        fixed_tags = [n for n in mesh.tag_names if n != moving_tag]
        fixed = np.unique(np.concatenate([mesh.vertices_with_tag(n) for n in fixed_tags]))
        known = np.zeros(nv, dtype=bool)
        known[self.moving] = True
        known[fixed] = True
        self.free = np.flatnonzero(~known)
        self._k_fm = k[self.free][:, self.moving].tocsr()
        self._lu = splu(k[self.free][:, self.free].tocsc())

    def displacement(self, moving_disp: np.ndarray) -> np.ndarray:
        """Full (nv, 2) displacement for prescribed (n_moving, 2) obstacle displacements."""
        d = np.zeros((self.mesh.n_vertices, 2))
        d[self.moving] = moving_disp
        d[self.free] = self._lu.solve(-(self._k_fm @ moving_disp))
        return d
