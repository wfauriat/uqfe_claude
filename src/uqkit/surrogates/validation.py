"""Surrogate validation metrics, cross-validation and learning curves."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import sparse as sp
from scipy.stats import norm


def q2(y, yhat) -> np.ndarray:
    """Predictive coefficient of determination 1 - SSE/SST, per output (column)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    sst = ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return 1.0 - ((y - yhat) ** 2).sum(axis=0) / sst


def rmse(y, yhat) -> np.ndarray:
    return np.sqrt(((np.asarray(y, float) - np.asarray(yhat, float)) ** 2).mean(axis=0))


def standardised_residuals(y, mean, std) -> np.ndarray:
    return (np.asarray(y, float) - mean) / np.asarray(std, float)


def coverage(y, mean, std, level: float = 0.95) -> np.ndarray:
    """Fraction of observations inside the central ``level`` Gaussian interval."""
    z = norm.ppf(0.5 + 0.5 * level)
    return (np.abs(standardised_residuals(y, mean, std)) <= z).mean(axis=0)


def _folds(n: int, k, seed: int) -> list[np.ndarray]:
    if k == "loo" or k >= n:
        return [np.array([i]) for i in range(n)]
    return list(np.array_split(np.random.default_rng(seed).permutation(n), int(k)))


def cross_validate(factory: Callable, X, y, k=10, seed: int = 0, closed_form: bool = False) -> dict:
    """K-fold or leave-one-out CV. ``factory()`` returns an unfitted regressor.

    With ``closed_form=True`` and k="loo" a fitted model's ``loo()`` is used (fixed
    hyperparameters).  Returns Q2, RMSE, coverage68/95 per output plus out-of-fold predictions.
    """
    X = np.atleast_2d(np.asarray(X, float))
    y = np.asarray(y, float)
    Y = y[:, None] if y.ndim == 1 else y
    n = X.shape[0]
    if closed_form and k == "loo":
        mu, var = factory().fit(X, y).loo()
        mu = mu.reshape(n, -1)
        sd = np.sqrt(var).reshape(n, -1)
    else:
        mu, sd = np.empty_like(Y), np.empty_like(Y)
        for te in _folds(n, k, seed):
            tr = np.setdiff1d(np.arange(n), te)
            m, s = factory().fit(X[tr], y[tr]).predict(X[te], return_std=True)
            mu[te], sd[te] = m.reshape(len(te), -1), s.reshape(len(te), -1)
    return {
        "q2": q2(Y, mu),
        "rmse": rmse(Y, mu),
        "coverage68": coverage(Y, mu, sd, 0.68),
        "coverage95": coverage(Y, mu, sd, 0.95),
        "mean": mu,
        "std": sd,
    }


def _wnorm2(E: np.ndarray, W) -> np.ndarray:
    if W is None:
        return np.einsum("ij,ij->i", E, E)
    EW = (W @ E.T).T if sp.issparse(W) else E @ np.asarray(W)
    return np.einsum("ij,ij->i", EW, E)


def cross_validate_field(factory: Callable, X, F, W=None, k=10, seed: int = 0) -> dict:
    """CV for field surrogates. Q2_W = 1 - sum ||F - Fhat||_W^2 / sum ||F - mean(F)||_W^2.

    Also returns the W-RMSE (sqrt of mean squared W-norm error per sample) and the pointwise
    coverage of the 68 / 95 % intervals over all nodes and samples.
    """
    X = np.atleast_2d(np.asarray(X, float))
    F = np.asarray(F, float)
    n = X.shape[0]
    mu, sd = np.empty_like(F), np.empty_like(F)
    for te in _folds(n, k, seed):
        tr = np.setdiff1d(np.arange(n), te)
        mu[te], sd[te] = factory().fit(X[tr], F[tr]).predict(X[te], return_std=True)
    err = _wnorm2(F - mu, W)
    tot = _wnorm2(F - F.mean(axis=0), W)
    sdp = np.where(sd > 0, sd, np.inf)
    return {
        "q2_w": float(1.0 - err.sum() / tot.sum()),
        "rmse_w": float(np.sqrt(err.mean())),
        "coverage68": float(coverage(F, mu, sdp, 0.68).mean()),
        "coverage95": float(coverage(F, mu, sdp, 0.95).mean()),
        "mean": mu,
        "std": sd,
    }


def learning_curve(factory: Callable, X, y, sizes, n_rep: int = 5, seed: int = 0) -> dict:
    """Q2 / RMSE on the held-out remainder versus training size (random subsets)."""
    X = np.atleast_2d(np.asarray(X, float))
    y = np.asarray(y, float)
    Y = y[:, None] if y.ndim == 1 else y
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    Q = np.empty((len(sizes), n_rep, Y.shape[1]))
    R = np.empty_like(Q)
    for a, m in enumerate(sizes):
        for r in range(n_rep):
            idx = rng.permutation(n)
            tr, te = idx[:m], idx[m:]
            p = np.asarray(factory().fit(X[tr], y[tr]).predict(X[te])).reshape(len(te), -1)
            Q[a, r], R[a, r] = q2(Y[te], p), rmse(Y[te], p)
    return {
        "sizes": np.asarray(sizes),
        "q2_mean": Q.mean(axis=1),
        "q2_std": Q.std(axis=1),
        "rmse_mean": R.mean(axis=1),
        "rmse_std": R.std(axis=1),
    }
