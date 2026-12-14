"""FE weights and derived fields for the adapter (the only place mixing ufe objects with arrays).

* ``field_weights``: P2 / P1 scalar mass matrices on the *reference* geometry (circle of diameter
  0.1) of a level, cached per process. Fields of different samples live on morphed meshes with the
  same topology and are compared node-to-node; the morphing is a smooth map, so the reference mass
  matrix is an approximation of each sample's own L2 inner product (exact for fixed geometry).
* ``speed``: |u| at the P2 nodes. ``vorticity``: omega = dv/dx - du/dy, L2-projected onto P1
  (solve M1 w = int omega phi_i on the sample's own mesh, using the P2 velocity gradients).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from ufe.fem import assembly
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.dfg import make_reference_mesh

P2_FIELDS = (
    "u_x",
    "u_y",
    "speed",
    "u_x_mean",
    "u_y_mean",
    "u_rms",
    "v_h1_amp",
)
P1_FIELDS = ("p", "vorticity", "p_mean", "p_rms")


@lru_cache(maxsize=4)
def reference_spaces(level: int) -> tuple[P2Space, P1Space]:
    V = P2Space(make_reference_mesh(level))
    return V, P1Space(V)


@lru_cache(maxsize=8)
def _mass(level: int, kind: str) -> sp.csr_matrix:
    V, Q = reference_spaces(level)
    return assembly.mass(V if kind == "P2" else Q).tocsr()


def field_kind(name: str) -> str:
    if name in P2_FIELDS:
        return "P2"
    if name in P1_FIELDS:
        return "P1"
    raise KeyError(f"unknown field {name!r}")


def field_weights(level: int, name: str) -> sp.csr_matrix:
    return _mass(level, field_kind(name))


def node_coordinates(level: int, name: str) -> np.ndarray:
    V, Q = reference_spaces(level)
    return (V if field_kind(name) == "P2" else Q).nodes


def speed(ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    return np.hypot(ux, uy)


def vorticity(V: P2Space, Q: P1Space, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """L2 projection of dv/dx - du/dy onto P1 on the mesh of ``V`` (P2 gradients, degree-6 rule)."""
    q = V.quad(6)
    g = q.g2  # (nt, nq, 6, 2)
    dvdx = np.einsum("tqi,ti->tq", g[..., 0], uy[V.dofs])
    dudy = np.einsum("tqi,ti->tq", g[..., 1], ux[V.dofs])
    local = np.einsum("tq,qi->ti", q.wdet * (dvdx - dudy), q.phi1)
    rhs = np.bincount(Q.dofs.ravel(), weights=local.ravel(), minlength=Q.ndofs)
    return splu(assembly.mass(Q).tocsc()).solve(rhs)
