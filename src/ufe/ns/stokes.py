"""Steady Stokes with Taylor-Hood P2/P1: ``-nu Lap u + grad p = f``, ``div u = 0``.

Dirichlet velocity on the given tags (values interpolated at the P2 nodes, curved midpoints
included), natural ("do-nothing") condition ``nu du/dn - p n = 0`` on every other tag. If all
tags are Dirichlet, the pressure is determined up to a constant: one pressure dof is pinned during
the solve and the result is shifted to zero mean. Sparse direct solve (SuperLU).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ufe.fem import assembly, norms
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.core import Mesh

VectorFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass
class StokesSolution:
    V: P2Space
    Q: P1Space
    u: np.ndarray  # stacked [u_x, u_y] P2 dofs
    p: np.ndarray  # P1 vertex dofs

    @property
    def ux(self) -> np.ndarray:
        return self.u[: self.V.ndofs]

    @property
    def uy(self) -> np.ndarray:
        return self.u[self.V.ndofs :]


def solve_stokes(
    mesh: Mesh,
    nu: float,
    dirichlet: Mapping[str, VectorFn],
    f: VectorFn | None = None,
    curved: bool = True,
    degree: int = 8,
) -> StokesSolution:
    """Solve steady Stokes. ``dirichlet[tag](x, y) -> (ux, uy)``; ``f(x, y) -> (fx, fy)``."""
    V = P2Space(mesh, curved=curved)
    Q = P1Space(V)
    N, nq = V.ndofs, Q.ndofs
    A = assembly.stiffness(V, coef=nu, degree=degree)
    B = assembly.divergence(V, Q, degree=degree)
    K = sp.bmat(
        [[A, None, B[:, :N].T], [None, A, B[:, N:].T], [B[:, :N], B[:, N:], None]], format="csr"
    )
    rhs = np.zeros(2 * N + nq)
    if f is not None:
        rhs[:N] = assembly.load(V, lambda x, y: f(x, y)[0], degree)
        rhs[N : 2 * N] = assembly.load(V, lambda x, y: f(x, y)[1], degree)
    dofs, vals = [], []
    for tag, g in dirichlet.items():
        bd = V.boundary_dofs(tag)
        gx, gy = g(V.nodes[bd, 0], V.nodes[bd, 1])
        dofs += [bd, N + bd]
        vals += [np.asarray(gx, float) * np.ones(bd.size), np.asarray(gy, float) * np.ones(bd.size)]
    pinned = set(dirichlet) >= set(mesh.tag_names)
    if pinned:
        dofs.append(np.array([2 * N]))
        vals.append(np.zeros(1))
    sysm = assembly.apply_dirichlet(K, rhs, np.concatenate(dofs), np.concatenate(vals))
    x = sysm.expand(spla.splu(sysm.K).solve(sysm.rhs))
    u, p = x[: 2 * N], x[2 * N :]
    if pinned:
        one = np.ones(nq)
        p = p - norms.integrate(Q, p) / norms.integrate(Q, one)
    return StokesSolution(V, Q, u, p)
