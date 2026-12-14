"""Standard analytic test functions with known UQ answers (shared by tests of all uqkit modules).

References: Ishigami & Homma (1990); Sobol' (1993) g-function; Saltelli et al. (2008),
*Global Sensitivity Analysis: The Primer*, Wiley, §4.6 (analytic Ishigami indices).
"""

from __future__ import annotations

import numpy as np


def ishigami(X: np.ndarray, a: float = 7.0, b: float = 0.1) -> np.ndarray:
    """Ishigami function, X (n, 3) with X_i ~ U(-pi, pi)."""
    X = np.atleast_2d(X)
    return np.sin(X[:, 0]) + a * np.sin(X[:, 1]) ** 2 + b * X[:, 2] ** 4 * np.sin(X[:, 0])


def ishigami_sobol(a: float = 7.0, b: float = 0.1) -> tuple[np.ndarray, np.ndarray, float]:
    """Analytic (first-order S, total ST, variance V) of the Ishigami function."""
    pi = np.pi
    v1 = 0.5 * (1 + b * pi**4 / 5) ** 2
    v2 = a**2 / 8
    v13 = b**2 * pi**8 * (1 / 18 - 1 / 50)
    var = v1 + v2 + v13
    S = np.array([v1, v2, 0.0]) / var
    ST = np.array([v1 + v13, v2, v13]) / var
    return S, ST, var


def sobol_g(X: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Sobol' g-function, X (n, d) with X_i ~ U(0, 1)."""
    X = np.atleast_2d(X)
    a = np.asarray(a, dtype=float)
    return np.prod((np.abs(4 * X - 2) + a) / (1 + a), axis=1)


def sobol_g_sobol(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Analytic (S, ST, V) of the g-function."""
    a = np.asarray(a, dtype=float)
    vi = 1.0 / (3.0 * (1 + a) ** 2)
    var = np.prod(1 + vi) - 1
    S = vi / var
    ST = vi * np.array([np.prod(np.delete(1 + vi, i)) for i in range(a.size)]) / var
    return S, ST, var


def branin(X: np.ndarray) -> np.ndarray:
    """Branin function on x1 in [-5, 10], x2 in [0, 15]."""
    X = np.atleast_2d(X)
    x1, x2 = X[:, 0], X[:, 1]
    b, c, r, s, t = 5.1 / (4 * np.pi**2), 5 / np.pi, 6.0, 10.0, 1 / (8 * np.pi)
    return (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s
