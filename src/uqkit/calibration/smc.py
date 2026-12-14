"""Tempered sequential Monte Carlo with adaptive tempering and MH rejuvenation.

References: Del Moral, Doucet, Jasra (2006), Sequential Monte Carlo samplers, JRSSB 68:411;
Jasra et al. (2011), Inference for Lévy-driven stochastic volatility models via adaptive SMC
(adaptive tempering by ESS); Douc & Cappé (2005) (systematic resampling). Target at temperature
b: prior(theta) * L(theta)^b; log evidence = sum_t log sum_i W_i w_i.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np


@dataclass
class SMCResult:
    particles: np.ndarray  # (n, d) equally weighted (resampled) posterior particles
    log_evidence: float
    temperatures: list = field(default_factory=list)
    acceptance: list = field(default_factory=list)


def systematic_resample(w: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Indices from normalised weights w (n,) by systematic resampling."""
    n = w.size
    pos = (rng.random() + np.arange(n)) / n
    idx = np.searchsorted(np.cumsum(w), pos)
    return np.minimum(idx, n - 1)


def _ess(logw: np.ndarray) -> float:
    w = np.exp(logw - logw.max())
    return float(w.sum() ** 2 / np.sum(w**2))


def smc_sampler(
    loglik: Callable[[np.ndarray], np.ndarray],
    logprior: Callable[[np.ndarray], np.ndarray],
    prior_sample: Callable[[int, np.random.Generator], np.ndarray],
    n_particles: int = 1000,
    ess_frac: float = 0.5,
    n_mcmc: int = 5,
    seed: int | None = 0,
    max_stages: int = 200,
) -> SMCResult:
    """Tempered SMC. ``loglik``/``logprior`` are vectorised: (n, d) -> (n,).

    Next temperature chosen by bisection so that ESS of the incremental weights equals
    ``ess_frac * n``; random-walk MH moves use 2.38^2/d times the weighted particle covariance
    with scale adapted to the acceptance rate.
    """
    rng = np.random.default_rng(seed)
    X = prior_sample(n_particles, rng)
    n, d = X.shape
    ll = np.asarray(loglik(X), float)
    lpri = np.asarray(logprior(X), float)
    beta, logZ, scale = 0.0, 0.0, 1.0
    temps, accs = [0.0], []
    for _ in range(max_stages):
        if beta >= 1.0:
            break
        llz = np.where(np.isfinite(ll), ll, -np.inf)
        if _ess((1.0 - beta) * llz) >= ess_frac * n:
            new = 1.0
        else:
            lo, hi = 0.0, 1.0 - beta
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                if _ess(mid * llz) < ess_frac * n:
                    hi = mid
                else:
                    lo = mid
            new = beta + max(lo, 1e-12)
        db = min(new, 1.0) - beta
        logw = db * llz
        mx = logw.max()
        logZ += mx + np.log(np.mean(np.exp(logw - mx)))
        w = np.exp(logw - mx)
        w /= w.sum()
        beta += db
        if abs(1.0 - beta) < 1e-12:
            beta = 1.0
        mean = w @ X
        C = (X - mean).T @ ((X - mean) * w[:, None]) + 1e-12 * np.eye(d)
        idx = systematic_resample(w, rng)
        X, ll, lpri = X[idx], ll[idx], lpri[idx]
        L = np.linalg.cholesky(C * 2.38**2 / d)
        acc_sum = 0.0
        for _ in range(n_mcmc):
            Y = X + scale * rng.standard_normal((n, d)) @ L.T
            lpy = np.asarray(logprior(Y), float)
            fin = np.isfinite(lpy)
            lly = np.full(n, -np.inf)
            if fin.any():
                lly[fin] = loglik(Y[fin])
            logr = (lpy + beta * lly) - (lpri + beta * ll)
            ok = np.log(rng.random(n)) < np.where(np.isnan(logr), -np.inf, logr)
            X[ok], ll[ok], lpri[ok] = Y[ok], lly[ok], lpy[ok]
            a = ok.mean()
            acc_sum += a
            scale *= np.exp(a - 0.3)
        temps.append(beta)
        accs.append(acc_sum / n_mcmc)
    return SMCResult(X, float(logZ), temps, accs)
