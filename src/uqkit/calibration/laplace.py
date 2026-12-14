"""Laplace approximation: multi-start bounded MAP, finite-difference Hessian, Gaussian posterior.

Reference: Bishop (2006), Pattern Recognition and Machine Learning, §4.4 (Laplace approximation and
its log-evidence ``log p(y) ~ log p* + d/2 log 2pi - 1/2 log det(-H)``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class LaplaceResult:
    mean: np.ndarray
    cov: np.ndarray
    log_post_max: float
    hessian: np.ndarray
    log_evidence: float

    def sample(self, n: int, seed: int | None = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.multivariate_normal(self.mean, self.cov, size=n)


def find_map(
    logpost: Callable[[np.ndarray], float],
    bounds: tuple[np.ndarray, np.ndarray],
    n_starts: int = 8,
    seed: int | None = 0,
    x0: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Maximise ``logpost`` within box bounds from several random starts (L-BFGS-B)."""
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    rng = np.random.default_rng(seed)
    starts = lo + (hi - lo) * rng.random((n_starts, lo.size))
    if x0 is not None:
        starts[0] = x0

    def obj(x):
        v = logpost(x)
        return -v if np.isfinite(v) else 1e100

    best_x, best_v = None, -np.inf
    for s in starts:
        res = minimize(obj, s, method="L-BFGS-B", bounds=list(zip(lo, hi, strict=True)))
        if -res.fun > best_v:
            best_x, best_v = res.x, -res.fun
    return best_x, float(best_v)


def fd_hessian(f: Callable[[np.ndarray], float], x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Central finite-difference Hessian of scalar f at x with per-coordinate steps h."""
    d = x.size
    H = np.empty((d, d))
    f0 = f(x)
    E = np.diag(h)
    for i in range(d):
        H[i, i] = (f(x + E[i]) - 2 * f0 + f(x - E[i])) / h[i] ** 2
        for j in range(i + 1, d):
            H[i, j] = H[j, i] = (
                f(x + E[i] + E[j]) - f(x + E[i] - E[j]) - f(x - E[i] + E[j]) + f(x - E[i] - E[j])
            ) / (4 * h[i] * h[j])
    return H


def laplace_approximation(
    logpost: Callable[[np.ndarray], float],
    bounds: tuple[np.ndarray, np.ndarray],
    n_starts: int = 8,
    seed: int | None = 0,
    rel_step: float = 1e-3,
    x0: np.ndarray | None = None,
) -> LaplaceResult:
    """Gaussian approximation at the MAP; FD step = ``rel_step`` * parameter range."""
    lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    xm, vm = find_map(logpost, bounds, n_starts, seed, x0)
    h = rel_step * (hi - lo)
    H = fd_hessian(logpost, xm, h)
    H = 0.5 * (H + H.T)
    cov = np.linalg.inv(-H)
    cov = 0.5 * (cov + cov.T)
    sign, logdet = np.linalg.slogdet(-H)
    logev = vm + 0.5 * xm.size * np.log(2 * np.pi) - 0.5 * logdet
    return LaplaceResult(xm, cov, vm, H, float(logev))
