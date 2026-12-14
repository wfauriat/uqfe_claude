"""MCMC samplers: adaptive Metropolis and affine-invariant ensemble sampler.

References
----------
* Haario, Saksman, Tamminen (2001), An adaptive Metropolis algorithm, Bernoulli 7:223
  (proposal covariance ``2.38^2/d * (C_t + eps I)``).
* Goodman & Weare (2010), Ensemble samplers with affine invariance, CAMCoS 5:65 (stretch move,
  ``Z ~ g(z) ∝ 1/sqrt(z)`` on [1/a, a], acceptance ``Z^(d-1) p(y)/p(x)``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class MCMCResult:
    samples: np.ndarray  # (chains, draws, d)
    acceptance: np.ndarray  # per chain
    logp: np.ndarray  # (chains, draws)


def adaptive_metropolis(
    logpost: Callable[[np.ndarray], float],
    x0: np.ndarray,
    n_draws: int = 2000,
    n_burn: int = 1000,
    thin: int = 1,
    prop_cov: np.ndarray | None = None,
    adapt_start: int = 100,
    eps: float = 1e-8,
    seed: int | None = 0,
) -> MCMCResult:
    """Independent adaptive-Metropolis chains started at x0 (chains, d).

    Adaptation runs during burn-in only (so the retained chain is a valid Markov chain); the
    final burn-in covariance is then frozen. Returns ``n_draws`` retained draws per chain.
    """
    x0 = np.atleast_2d(np.asarray(x0, float))
    nc, d = x0.shape
    rng = np.random.default_rng(seed)
    sd = 2.38**2 / d
    total = n_burn + n_draws * thin
    samples = np.empty((nc, n_draws, d))
    logps = np.empty((nc, n_draws))
    acc = np.zeros(nc)
    for c in range(nc):
        x = x0[c].copy()
        lp = logpost(x)
        if not np.isfinite(lp):
            raise ValueError(f"chain {c} starts at non-finite log posterior")
        C0 = np.eye(d) * 0.1**2 if prop_cov is None else np.asarray(prop_cov, float)
        mean, M2, cnt = x.copy(), np.zeros((d, d)), 1
        L = np.linalg.cholesky(sd * C0)
        k = 0
        for t in range(total):
            y = x + L @ rng.standard_normal(d)
            lpy = logpost(y)
            a = t >= n_burn
            if np.log(rng.random()) < lpy - lp:
                x, lp = y, lpy
                if a:
                    acc[c] += 1
            if t < n_burn:
                cnt += 1
                dlt = x - mean
                mean = mean + dlt / cnt
                M2 += np.outer(dlt, x - mean)
                if t >= adapt_start and t % 10 == 0:
                    L = np.linalg.cholesky(sd * (M2 / (cnt - 1) + eps * np.eye(d)))
            elif (t - n_burn) % thin == thin - 1:
                samples[c, k], logps[c, k] = x, lp
                k += 1
    return MCMCResult(samples, acc / (n_draws * thin), logps)


def ensemble_sampler(
    logpost: Callable,
    x0: np.ndarray,
    n_draws: int = 1000,
    n_burn: int = 500,
    thin: int = 1,
    a: float = 2.0,
    vectorized: bool = False,
    seed: int | None = 0,
) -> MCMCResult:
    """Goodman-Weare stretch-move ensemble sampler; x0 (walkers, d), walkers >= 2.

    Walkers are returned as the 'chains' axis. If ``vectorized`` logpost maps (n, d) -> (n,).
    """
    X = np.array(x0, float)
    nw, d = X.shape
    if nw < 2 or nw % 2:
        raise ValueError("need an even number of walkers >= 2")
    rng = np.random.default_rng(seed)
    f = logpost if vectorized else (lambda Z: np.array([logpost(z) for z in Z]))
    lp = np.asarray(f(X), float)
    if not np.all(np.isfinite(lp)):
        raise ValueError("initial walkers must have finite log posterior")
    h = nw // 2
    halves = (slice(0, h), slice(h, nw))
    total = n_burn + n_draws * thin
    samples = np.empty((nw, n_draws, d))
    logps = np.empty((nw, n_draws))
    acc = np.zeros(nw)
    k = 0
    for t in range(total):
        for s in range(2):
            act, oth = halves[s], halves[1 - s]
            m = X[act].shape[0]
            comp = X[oth][rng.integers(0, X[oth].shape[0], m)]
            z = ((a - 1) * rng.random(m) + 1) ** 2 / a
            Y = comp + z[:, None] * (X[act] - comp)
            lpy = np.asarray(f(Y), float)
            with np.errstate(invalid="ignore"):
                logr = (d - 1) * np.log(z) + lpy - lp[act]
            ok = np.log(rng.random(m)) < np.where(np.isnan(logr), -np.inf, logr)
            idx = np.arange(nw)[act][ok]
            X[idx], lp[idx] = Y[ok], lpy[ok]
            if t >= n_burn:
                acc[idx] += 1
        if t >= n_burn and (t - n_burn) % thin == thin - 1:
            samples[:, k], logps[:, k] = X, lp
            k += 1
    return MCMCResult(samples, acc / (n_draws * thin), logps)
