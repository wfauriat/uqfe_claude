"""L2 and H1-seminorm errors of FE functions against exact callables (isoparametric quadrature)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ufe.fem.space import P1Space, P2Space

Space = P1Space | P2Space


def _values(V: Space, u: np.ndarray, q) -> np.ndarray:
    return np.einsum("qi,ti->tq", V.phi(q), u[V.dofs])


def _grads(V: Space, u: np.ndarray, q) -> np.ndarray:
    return np.einsum("tqia,ti->tqa", V.grad(q), u[V.dofs])


def l2_error(V: Space, u: np.ndarray, exact: Callable, degree: int = 10) -> float:
    """``|| u_h - exact ||_L2`` with exact(x, y) -> array."""
    q = V.quad(degree)
    ex = np.asarray(exact(q.x[..., 0], q.x[..., 1]), dtype=float)
    return float(np.sqrt(np.sum(q.wdet * (_values(V, u, q) - ex) ** 2)))


def l2_norm(V: Space, u: np.ndarray, degree: int = 10) -> float:
    q = V.quad(degree)
    return float(np.sqrt(np.sum(q.wdet * _values(V, u, q) ** 2)))


def h1_seminorm_error(V: Space, u: np.ndarray, grad_exact: Callable, degree: int = 10) -> float:
    """``|u_h - exact|_H1`` with grad_exact(x, y) -> array (..., 2) (or tuple (gx, gy))."""
    q = V.quad(degree)
    ge = grad_exact(q.x[..., 0], q.x[..., 1])
    ge = np.stack(ge, axis=-1) if isinstance(ge, tuple | list) else np.asarray(ge, dtype=float)
    d = _grads(V, u, q) - ge
    return float(np.sqrt(np.sum(q.wdet * np.sum(d**2, axis=-1))))


def integrate(V: Space, u: np.ndarray, degree: int = 8) -> float:
    """``int u_h dx``."""
    q = V.quad(degree)
    return float(np.sum(q.wdet * _values(V, u, q)))
