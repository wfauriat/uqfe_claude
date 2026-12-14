"""Core P1 mesh container shared by every ufe module (frozen contract, see docs/DESIGN.md).

Higher-order (P2, isoparametric) information is *derived* from this container by ``ufe.fem``:
edge midpoints are created there, and midpoints of edges whose tag has an entry in ``curves``
are moved onto the exact curve by calling ``curves[tag](points)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

Projector = Callable[[np.ndarray], np.ndarray]
"""Maps an (n, 2) array of points to their projection on an exact boundary curve."""


@dataclass
class Mesh:
    points: np.ndarray  # (nv, 2) float64 vertex coordinates
    triangles: np.ndarray  # (nt, 3) int64 vertex indices, counter-clockwise
    boundary_edges: np.ndarray  # (nb, 2) int64 vertex indices of boundary edges
    boundary_tags: np.ndarray  # (nb,) int64 tag of each boundary edge
    tag_names: dict[str, int] = field(default_factory=dict)  # e.g. {"inflow": 1, ...}
    curves: dict[int, Projector] = field(default_factory=dict)  # tag -> exact-curve projector

    @property
    def n_vertices(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_triangles(self) -> int:
        return int(self.triangles.shape[0])

    def tag(self, name: str) -> int:
        return self.tag_names[name]

    def edges_with_tag(self, name: str) -> np.ndarray:
        """Boundary edges (k, 2) carrying the named tag."""
        return self.boundary_edges[self.boundary_tags == self.tag_names[name]]

    def vertices_with_tag(self, name: str) -> np.ndarray:
        """Sorted unique vertex indices lying on edges with the named tag."""
        return np.unique(self.edges_with_tag(name))

    def signed_areas(self) -> np.ndarray:
        p = self.points[self.triangles]
        d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        return 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])

    def validate(self) -> None:
        """Raise ValueError if the mesh is not a valid CCW triangulation with tagged boundary."""
        if np.any(self.signed_areas() <= 0):
            raise ValueError("mesh has non-positive (inverted or degenerate) triangles")
        e = np.sort(self.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        uniq, cnt = np.unique(e, axis=0, return_counts=True)
        if np.any(cnt > 2):
            raise ValueError("non-manifold edge")
        bnd = {tuple(x) for x in uniq[cnt == 1]}
        tagged = {tuple(x) for x in np.sort(self.boundary_edges, axis=1)}
        if bnd != tagged:
            raise ValueError("boundary_edges do not match the topological boundary")
