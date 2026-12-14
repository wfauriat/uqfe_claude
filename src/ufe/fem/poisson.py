"""Scalar Poisson solver ``-Delta u = f`` with Dirichlet data (verification helper)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import scipy.sparse.linalg as spla

from ufe.fem import assembly
from ufe.fem.space import P1Space, P2Space


def solve_poisson(
    V: P1Space | P2Space,
    f: Callable,
    g: Callable,
    tags: Sequence[str] | None = None,
    degree: int = 8,
) -> np.ndarray:
    """Solve ``-Delta u = f`` with ``u = g`` (interpolated at nodes) on the tags (default: all)."""
    names = list(V.mesh.tag_names) if tags is None else list(tags)
    K = assembly.stiffness(V, degree=degree)
    rhs = assembly.load(V, f, degree=degree)
    bd = V.boundary_dofs(names)
    nodes = V.nodes[bd]
    sysm = assembly.apply_dirichlet(K, rhs, bd, np.asarray(g(nodes[:, 0], nodes[:, 1])))
    return sysm.expand(spla.splu(sysm.K).solve(sysm.rhs))
