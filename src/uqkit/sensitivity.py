"""Variance-based (Sobol') and Morris sensitivity analysis from plain numpy arrays.

References
----------
* Saltelli et al. (2010), Variance based sensitivity analysis of model output. Design and
  estimator for the total sensitivity index, Comput. Phys. Commun. 181:259 (first-order estimator
  ``mean(yB * (yAB_i - yA)) / Var``).
* Jansen (1999), Analysis of variance designs for model output, Comput. Phys. Commun. 117:35
  (total-order estimator ``mean((yA - yAB_i)^2) / (2 Var)``).
* Morris (1991), Technometrics 33:161; Campolongo, Cariboni, Saltelli (2007), Environ. Model.
  Softw. 22:1509 (mu* = mean |EE|).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import qmc


@dataclass
class SobolResult:
    """Sobol' indices. S, ST have shape (d,) for scalar output or (d, m) for vector output.

    S_conf, ST_conf have shape (2, d[, m]) holding the (lower, upper) percentile bounds.
    """

    S: np.ndarray
    ST: np.ndarray
    S_conf: np.ndarray
    ST_conf: np.ndarray
    var: np.ndarray | float
    n_dropped: int
    n_used: int = 0


def _estimates(
    yA: np.ndarray, yB: np.ndarray, yAB: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """yA, yB (n, m); yAB (d, n, m) -> S (d, m), ST (d, m), var (m,)."""
    both = np.concatenate([yA, yB], axis=0)
    var = both.var(axis=0, ddof=1)
    safe = np.where(var > 0, var, np.nan)
    S = np.mean(yB[None] * (yAB - yA[None]), axis=1) / safe
    ST = 0.5 * np.mean((yA[None] - yAB) ** 2, axis=1) / safe
    return S, ST, var


def sobol_from_saltelli(
    yA: np.ndarray,
    yB: np.ndarray,
    yAB: np.ndarray,
    n_boot: int = 200,
    conf: float = 0.95,
    seed: int | None = 0,
) -> SobolResult:
    """Sobol' first/total indices with percentile bootstrap CIs from a Saltelli design.

    yA, yB: (n,) or (n, m); yAB: (d, n) or (d, n, m) (row i evaluated at A with column i from B).
    Base-sample rows containing NaN in any of A, B, AB are dropped (count in ``n_dropped``).
    """
    yA = np.asarray(yA, float)
    yB = np.asarray(yB, float)
    yAB = np.asarray(yAB, float)
    scalar = yA.ndim == 1
    if scalar:
        yA, yB, yAB = yA[:, None], yB[:, None], yAB[:, :, None]
    bad = ~(np.isfinite(yA).all(1) & np.isfinite(yB).all(1) & np.isfinite(yAB).all((0, 2)))
    n_dropped = int(bad.sum())
    yA, yB, yAB = yA[~bad], yB[~bad], yAB[:, ~bad]
    n = yA.shape[0]
    if n < 2:
        raise ValueError("too few valid rows for Sobol' estimation")
    S, ST, var = _estimates(yA, yB, yAB)
    rng = np.random.default_rng(seed)
    Sb = np.empty((n_boot,) + S.shape)
    STb = np.empty_like(Sb)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        Sb[b], STb[b], _ = _estimates(yA[idx], yB[idx], yAB[:, idx])
    lo, hi = 100 * (1 - conf) / 2, 100 * (1 + conf) / 2
    S_conf = np.nanpercentile(Sb, [lo, hi], axis=0)
    ST_conf = np.nanpercentile(STb, [lo, hi], axis=0)
    if scalar:
        S, ST, var = S[:, 0], ST[:, 0], float(var[0])
        S_conf, ST_conf = S_conf[:, :, 0], ST_conf[:, :, 0]
    return SobolResult(S, ST, S_conf, ST_conf, var, n_dropped, n)


def sobol_indices(
    f: Callable[[np.ndarray], np.ndarray],
    sampler_unit_to_x: Callable[[np.ndarray], np.ndarray],
    d: int,
    n: int = 1024,
    seed: int | None = 0,
    n_boot: int = 200,
    conf: float = 0.95,
) -> SobolResult:
    """Sobol' indices of ``f`` using a scrambled Sobol sequence Saltelli design.

    ``sampler_unit_to_x`` maps U (N, d) in [0,1]^d to physical X (N, d); ``f`` maps X (N, d) to
    (N,) or (N, m) and is called once on the whole stacked design. Cost: n (d + 2) evaluations.
    """
    U = qmc.Sobol(2 * d, scramble=True, seed=seed).random(n)
    UA, UB = U[:, :d], U[:, d:]
    blocks = [UA, UB]
    for i in range(d):
        UAB = UA.copy()
        UAB[:, i] = UB[:, i]
        blocks.append(UAB)
    X = sampler_unit_to_x(np.concatenate(blocks, axis=0))
    y = np.asarray(f(X), float)
    y = y.reshape(y.shape[0], -1) if y.ndim > 1 else y
    yA, yB = y[:n], y[n : 2 * n]
    yAB = y[2 * n :].reshape((d, n) + y.shape[1:])
    return sobol_from_saltelli(yA, yB, yAB, n_boot=n_boot, conf=conf, seed=seed)


@dataclass
class MorrisResult:
    """Morris screening measures per factor (shape (d,)); mu_star_conf is (2, d)."""

    mu: np.ndarray
    mu_star: np.ndarray
    sigma: np.ndarray
    mu_star_conf: np.ndarray
    ee: np.ndarray  # (r, d) elementary effects


def morris_indices(
    trajectories: np.ndarray,
    Y: np.ndarray,
    delta: float | None = None,
    n_boot: int = 200,
    conf: float = 0.95,
    seed: int | None = 0,
) -> MorrisResult:
    """Elementary-effect statistics from Morris trajectories.

    trajectories (r, d+1, d): consecutive points differ in exactly one coordinate; Y (r, d+1).
    The step of factor i is its signed coordinate change (or ``sign * delta`` if delta given).
    """
    T = np.asarray(trajectories, float)
    Y = np.asarray(Y, float)
    r, p, d = T.shape
    if p != d + 1:
        raise ValueError("trajectories must have shape (r, d+1, d)")
    dx = np.diff(T, axis=1)  # (r, d, d)
    dy = np.diff(Y, axis=1)  # (r, d)
    changed = np.argmax(np.abs(dx), axis=2)  # (r, d) factor moved at each step
    step = np.take_along_axis(dx, changed[:, :, None], axis=2)[:, :, 0]
    if delta is not None:
        step = np.sign(step) * delta
    ee_step = dy / step
    ee = np.full((r, d), np.nan)
    rows = np.repeat(np.arange(r), d)
    ee[rows, changed.ravel()] = ee_step.ravel()
    mu = np.nanmean(ee, axis=0)
    mu_star = np.nanmean(np.abs(ee), axis=0)
    sigma = np.nanstd(ee, axis=0, ddof=1)
    rng = np.random.default_rng(seed)
    boots = np.empty((n_boot, d))
    for b in range(n_boot):
        boots[b] = np.nanmean(np.abs(ee[rng.integers(0, r, r)]), axis=0)
    lo, hi = 100 * (1 - conf) / 2, 100 * (1 + conf) / 2
    return MorrisResult(mu, mu_star, sigma, np.nanpercentile(boots, [lo, hi], axis=0), ee)
