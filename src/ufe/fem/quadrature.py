"""Quadrature rules on the reference triangle (area 1/2) and on [0, 1].

* Degrees 1, 2 and 4 use classical symmetric rules (centroid, 3-point interior rule, and the
  6-point rule of Strang & Fix 1973 / Dunavant 1985, degree 4).
* Higher degrees use the collapsed (Duffy) tensor rule: Gauss-Jacobi (weight 1-u) in the collapsed
  direction times Gauss-Legendre, with ``n = ceil((degree + 1) / 2)`` points per direction
  (exact for polynomials of total degree ``degree``; not symmetric). Cf. Karniadakis & Sherwin,
  "Spectral/hp Element Methods for CFD", sec. 4.1.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy.special import roots_jacobi


def gauss_legendre_01(n: int) -> tuple[np.ndarray, np.ndarray]:
    """n-point Gauss-Legendre nodes and weights on [0, 1] (exact to degree 2n-1)."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _sym3(a: float) -> np.ndarray:
    b = 1.0 - 2.0 * a
    return np.array([[a, a], [b, a], [a, b]])


@cache
def triangle_rule(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Points (nq, 2) and weights (nq,) on the reference triangle, exact to ``degree``."""
    if degree < 0:
        raise ValueError("degree must be >= 0")
    if degree <= 1:
        return np.array([[1 / 3, 1 / 3]]), np.array([0.5])
    if degree == 2:
        return _sym3(1 / 6), np.full(3, 1 / 6)
    if degree <= 4:
        a, wa = 0.445948490915965, 0.223381589678011 / 2
        b, wb = 0.091576213509771, 0.109951743655322 / 2
        return np.vstack([_sym3(a), _sym3(b)]), np.array([wa] * 3 + [wb] * 3)
    n = (degree + 2) // 2
    xu, wu = roots_jacobi(n, 1.0, 0.0)  # weight (1 - x) on [-1, 1]
    u = 0.5 * (1.0 + xu)
    wu = wu / 4.0  # int_0^1 (1-u) f du
    v, wv = gauss_legendre_01(n)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pts = np.column_stack([uu.ravel(), (vv * (1.0 - uu)).ravel()])
    w = np.outer(wu, wv).ravel()
    return pts, w
