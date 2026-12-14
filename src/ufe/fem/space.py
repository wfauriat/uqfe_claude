"""Isoparametric P2 geometry and the P2 / P1 function spaces built on it.

``P2Space(mesh)`` owns the geometry: global edges (sorted vertex pairs), triangle -> 6 dofs map
(3 vertices then the 3 edges opposite vertices 0, 1, 2), P2 node coordinates, and per-element
geometry nodes. Midpoints of boundary edges whose tag has a projector in ``mesh.curves`` are moved
onto the exact curve (``curved=True``), giving an isoparametric P2 map; ``curved=False`` keeps
straight midpoints. DoF numbering: vertices ``0..nv-1`` then edges ``nv..nv+ne-1``.

``P1Space`` shares the same (possibly curved) element maps, so P1 and P2 integrals use one
quadrature data set (``QuadData``).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np

from ufe.fem import basis
from ufe.fem.quadrature import triangle_rule
from ufe.mesh.core import Mesh


class QuadData:
    """Quadrature data of the element maps at a given degree.

    Attributes: ``ref_pts (nq,2)``, ``ref_w (nq,)``, ``x (nt,nq,2)`` physical points,
    ``detJ (nt,nq)``, ``wdet = ref_w * detJ``, ``JinvT (nt,nq,2,2)`` (inverse transpose Jacobian),
    ``phi1 (nq,3)``, ``phi2 (nq,6)`` reference values; ``g1 (nt,nq,3,2)`` and ``g2 (nt,nq,6,2)``
    physical gradients (lazily computed).
    """

    def __init__(self, geom_nodes: np.ndarray, degree: int):
        self.degree = degree
        self.ref_pts, self.ref_w = triangle_rule(degree)
        self.phi1 = basis.p1_values(self.ref_pts)
        self.phi2 = basis.p2_values(self.ref_pts)
        self._dref2 = basis.p2_ref_grads(self.ref_pts)
        self._dref1 = basis.p1_ref_grads(self.ref_pts)
        self.x = np.einsum("qi,tic->tqc", self.phi2, geom_nodes)
        J = np.einsum("tia,qib->tqab", geom_nodes, self._dref2)
        a, b, c, d = J[..., 0, 0], J[..., 0, 1], J[..., 1, 0], J[..., 1, 1]
        det = a * d - b * c
        if np.any(det <= 0):
            raise ValueError("non-positive Jacobian determinant in isoparametric map")
        self.detJ = det
        self.wdet = det * self.ref_w[None, :]
        JinvT = np.empty_like(J)
        JinvT[..., 0, 0], JinvT[..., 0, 1] = d / det, -c / det
        JinvT[..., 1, 0], JinvT[..., 1, 1] = -b / det, a / det
        self.JinvT = JinvT

    @property
    def nq(self) -> int:
        return int(self.ref_w.shape[0])

    @cached_property
    def g2(self) -> np.ndarray:
        return np.einsum("tqab,qib->tqia", self.JinvT, self._dref2)

    @cached_property
    def g1(self) -> np.ndarray:
        return np.einsum("tqab,qib->tqia", self.JinvT, self._dref1)


class P2Space:
    """P2 Lagrange space on isoparametric P2 triangles (also the geometry owner)."""

    degree = 2
    nloc = 6

    def __init__(self, mesh: Mesh, curved: bool = True):
        self.mesh = mesh
        self.curved = curved
        nv = mesh.n_vertices
        tri = mesh.triangles
        pairs = tri[:, [1, 2, 2, 0, 0, 1]].reshape(-1, 2)  # local edge k opposite vertex k
        pairs = np.sort(pairs, axis=1)
        keys = pairs[:, 0] * nv + pairs[:, 1]
        uniq, inv = np.unique(keys, return_inverse=True)
        self._keys = uniq
        self.edges = np.column_stack([uniq // nv, uniq % nv])
        self.tri_edges = inv.reshape(-1, 3)
        ne = self.edges.shape[0]
        self.n_edges = ne
        self.ndofs = nv + ne
        self.dofs = np.concatenate([tri, nv + self.tri_edges], axis=1)
        nodes = np.empty((self.ndofs, 2))
        nodes[:nv] = mesh.points
        nodes[nv:] = 0.5 * (mesh.points[self.edges[:, 0]] + mesh.points[self.edges[:, 1]])
        if curved:
            for tag, proj in mesh.curves.items():
                sel = mesh.boundary_edges[mesh.boundary_tags == tag]
                if sel.shape[0] == 0:
                    continue
                eid = self.edge_index(sel)
                nodes[nv + eid] = proj(nodes[nv + eid])
        self.nodes = nodes
        self.geometry = nodes[self.dofs]  # (nt, 6, 2) per-element geometry nodes
        self._quads: dict[int, QuadData] = {}

    @property
    def geom(self) -> P2Space:
        return self

    def edge_index(self, pairs: np.ndarray) -> np.ndarray:
        """Global edge ids of vertex pairs (k, 2) (order-insensitive)."""
        p = np.sort(np.asarray(pairs), axis=1)
        keys = p[:, 0] * self.mesh.n_vertices + p[:, 1]
        idx = np.searchsorted(self._keys, keys)
        if np.any(idx >= self._keys.size) or np.any(
            self._keys[np.minimum(idx, self._keys.size - 1)] != keys
        ):
            raise KeyError("pair is not an edge of the mesh")
        return idx

    def quad(self, degree: int = 6) -> QuadData:
        if degree not in self._quads:
            self._quads[degree] = QuadData(self.geometry, degree)
        return self._quads[degree]

    def phi(self, q: QuadData) -> np.ndarray:
        return q.phi2

    def grad(self, q: QuadData) -> np.ndarray:
        return q.g2

    def _tag_list(self, tags: str | Sequence[str]) -> list[str]:
        return [tags] if isinstance(tags, str) else list(tags)

    def boundary_dofs(self, tags: str | Sequence[str]) -> np.ndarray:
        """Sorted P2 dofs (vertices and edge midpoints) on the boundary tag(s)."""
        out = []
        for name in self._tag_list(tags):
            e = self.mesh.edges_with_tag(name)
            out.append(e.ravel())
            out.append(self.mesh.n_vertices + self.edge_index(e))
        return np.unique(np.concatenate(out))

    def interpolate(self, f) -> np.ndarray:
        """Nodal interpolation of f(x, y) at the P2 nodes (curved midpoints if curved)."""
        return np.asarray(f(self.nodes[:, 0], self.nodes[:, 1]), dtype=float)


class P1Space:
    """P1 Lagrange space on the same element maps as a ``P2Space``."""

    degree = 1
    nloc = 3

    def __init__(self, geometry: P2Space | Mesh, curved: bool = True):
        self.geometry_space = (
            geometry if isinstance(geometry, P2Space) else P2Space(geometry, curved)
        )
        self.mesh = self.geometry_space.mesh
        self.dofs = self.mesh.triangles
        self.ndofs = self.mesh.n_vertices
        self.nodes = self.mesh.points

    @property
    def geom(self) -> P2Space:
        return self.geometry_space

    def quad(self, degree: int = 6) -> QuadData:
        return self.geometry_space.quad(degree)

    def phi(self, q: QuadData) -> np.ndarray:
        return q.phi1

    def grad(self, q: QuadData) -> np.ndarray:
        return q.g1

    def boundary_dofs(self, tags: str | Sequence[str]) -> np.ndarray:
        names = [tags] if isinstance(tags, str) else list(tags)
        return np.unique(np.concatenate([self.mesh.vertices_with_tag(n) for n in names]))

    def interpolate(self, f) -> np.ndarray:
        return np.asarray(f(self.nodes[:, 0], self.nodes[:, 1]), dtype=float)
