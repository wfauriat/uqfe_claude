"""MCMC convergence diagnostics: split-Rhat, effective sample size, MCSE, summary table.

References: Gelman et al. (2013), Bayesian Data Analysis 3rd ed., §11.4-11.5 (split-Rhat, ESS);
Vehtari et al. (2021), Rank-normalization, folding, and localization, Bayesian Analysis 16:667;
Geyer (1992), Practical MCMC, Stat. Sci. 7:473 (initial monotone positive sequence).
All functions take samples (chains, draws) or (chains, draws, d).
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata


def _split(x: np.ndarray) -> np.ndarray:
    """(chains, draws) -> (2*chains, draws//2)."""
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, -n:]], axis=0)


def _rank_normalise(x: np.ndarray) -> np.ndarray:
    r = rankdata(x.ravel()).reshape(x.shape)
    return ndtri((r - 0.375) / (x.size + 0.25))


def _rhat1(x: np.ndarray, rank: bool) -> float:
    if rank:
        x = _rank_normalise(x)
    x = _split(x)
    n = x.shape[1]
    W = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1)
    if W == 0:
        return np.nan
    return float(np.sqrt(((n - 1) / n * W + B / n) / W))


def _ess1(x: np.ndarray) -> float:
    x = _split(x)
    m, n = x.shape
    xc = x - x.mean(axis=1, keepdims=True)
    f = np.fft.rfft(xc, n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n  # biased autocovariance
    W = x.var(axis=1, ddof=1).mean()
    B = n * x.mean(axis=1).var(ddof=1)
    var_plus = (n - 1) / n * W + B / n
    if var_plus == 0:
        return np.nan
    rho = 1.0 - (W - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    npairs = (n - 1) // 2
    P = rho[0 : 2 * npairs : 2] + rho[1 : 2 * npairs : 2]
    tau = -1.0
    prev = np.inf
    for p in P:
        if p < 0:
            break
        p = min(p, prev)
        prev = p
        tau += 2 * p
    tau = max(tau, 1.0 / np.log10(m * n)) if tau > 0 else 1.0 / np.log10(m * n)
    return float(m * n / tau)


def _apply(fn, samples: np.ndarray, **kw) -> np.ndarray:
    s = np.asarray(samples, float)
    if s.ndim == 2:
        return np.asarray(fn(s, **kw))
    return np.array([fn(s[:, :, j], **kw) for j in range(s.shape[2])])


def split_rhat(samples: np.ndarray, rank_normalised: bool = False) -> np.ndarray | float:
    """Split-Rhat per parameter (optionally rank-normalised, max with folded not included)."""
    return _apply(_rhat1, samples, rank=rank_normalised)


def effective_sample_size(samples: np.ndarray) -> np.ndarray | float:
    """Bulk ESS per parameter (split chains, Geyer initial monotone sequence)."""
    return _apply(_ess1, samples)


def mcse_mean(samples: np.ndarray) -> np.ndarray | float:
    """Monte Carlo standard error of the posterior mean: sd / sqrt(ESS)."""
    s = np.asarray(samples, float)
    flat = s.reshape(-1, s.shape[-1]) if s.ndim == 3 else s.reshape(-1)
    return flat.std(axis=0, ddof=1) / np.sqrt(effective_sample_size(s))


def summary(samples: np.ndarray, names: list[str] | None = None) -> str:
    """Plain-text table: mean, sd, MCSE, 2.5/97.5 %, ESS, Rhat per parameter."""
    s = np.asarray(samples, float)
    if s.ndim == 2:
        s = s[:, :, None]
    d = s.shape[2]
    names = names or [f"theta{j}" for j in range(d)]
    flat = s.reshape(-1, d)
    rh, es, mc = split_rhat(s), effective_sample_size(s), mcse_mean(s)
    q = np.percentile(flat, [2.5, 97.5], axis=0)
    lines = [
        f"{'name':>10} {'mean':>10} {'sd':>10} {'mcse':>9} {'2.5%':>10} {'97.5%':>10} "
        f"{'ess':>8} {'rhat':>6}"
    ]
    for j in range(d):
        lines.append(
            f"{names[j]:>10} {flat[:, j].mean():10.4g} {flat[:, j].std(ddof=1):10.4g} "
            f"{np.atleast_1d(mc)[j]:9.2g} {q[0, j]:10.4g} {q[1, j]:10.4g} "
            f"{np.atleast_1d(es)[j]:8.0f} {np.atleast_1d(rh)[j]:6.3f}"
        )
    return "\n".join(lines)
