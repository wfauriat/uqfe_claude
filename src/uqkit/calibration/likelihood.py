"""Gaussian likelihood with surrogate-uncertainty inflation and log-posterior helpers.

The covariance used is Sigma(theta) = noise_cov + surrogate_cov(theta) (SPEC U-g), so a surrogate
that reports its predictive variance widens the likelihood rather than being trusted blindly.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np


class GaussianLikelihood:
    """log N(y_obs | mean(theta), noise_cov + surrogate_cov(theta)).

    noise_cov: scalar (variance, times identity), (k,) variances, or (k, k) covariance.
    predictor(theta (d,)) -> mean (k,) | (mean, var (k,)) | (mean, cov (k, k)).
    If ``batched`` the predictor takes theta (n, d) and returns mean (n, k) | (mean, var (n, k))
    | (mean, cov (n, k, k)), enabling ``log_prob_batch`` in one call.
    """

    def __init__(self, y_obs, noise_cov, predictor: Callable, batched: bool = False):
        self.y = np.atleast_1d(np.asarray(y_obs, float))
        k = self.y.size
        nc = np.asarray(noise_cov, float)
        if nc.ndim == 0:
            nc = nc * np.eye(k)
        elif nc.ndim == 1:
            nc = np.diag(nc)
        if nc.shape != (k, k):
            raise ValueError("noise_cov shape mismatch")
        self.noise = nc
        self.k = k
        self.predictor = predictor
        self.batched = batched

    def _cov_batch(self, extra: np.ndarray | None, n: int) -> np.ndarray:
        S = np.broadcast_to(self.noise, (n, self.k, self.k)).copy()
        if extra is not None:
            extra = np.asarray(extra, float)
            if extra.ndim == 2:  # (n, k) variances
                S[:, np.arange(self.k), np.arange(self.k)] += extra
            else:
                S += extra
        return S

    def _logpdf(self, mean: np.ndarray, S: np.ndarray) -> np.ndarray:
        r = self.y[None, :] - mean  # (n, k)
        L = np.linalg.cholesky(S)
        z = np.linalg.solve(L, r[:, :, None])[:, :, 0]
        logdet = 2.0 * np.log(np.diagonal(L, axis1=1, axis2=2)).sum(axis=1)
        return -0.5 * (np.sum(z**2, axis=1) + logdet + self.k * np.log(2 * np.pi))

    @staticmethod
    def _split(out):
        if isinstance(out, tuple):
            return np.asarray(out[0], float), np.asarray(out[1], float)
        return np.asarray(out, float), None

    def log_prob_batch(self, thetas: np.ndarray) -> np.ndarray:
        """Log-likelihood for thetas (n, d) -> (n,)."""
        thetas = np.atleast_2d(thetas)
        n = thetas.shape[0]
        if self.batched:
            mean, extra = self._split(self.predictor(thetas))
            mean = mean.reshape(n, self.k)
        else:
            means, extras = [], []
            for th in thetas:
                m, e = self._split(self.predictor(th))
                means.append(m.reshape(self.k))
                extras.append(e)
            mean = np.stack(means)
            extra = None
            if extras[0] is not None:
                extra = np.stack(
                    [np.reshape(e, (self.k,) if e.ndim <= 1 else (self.k, self.k)) for e in extras]
                )
        return self._logpdf(mean, self._cov_batch(extra, n))

    def __call__(self, theta: np.ndarray) -> float:
        return float(self.log_prob_batch(np.atleast_2d(theta))[0])


def uniform_prior(lower, upper) -> Callable[[np.ndarray], np.ndarray]:
    """Independent uniform log-prior; accepts (d,) or (n, d), returns scalar or (n,)."""
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    const = -np.sum(np.log(hi - lo))

    def logprior(x):
        x = np.asarray(x, float)
        inside = np.all((x >= lo) & (x <= hi), axis=-1)
        return np.where(inside, const, -np.inf)

    return logprior


def normal_prior(mean, std) -> Callable[[np.ndarray], np.ndarray]:
    """Independent normal log-prior; accepts (d,) or (n, d)."""
    m, s = np.asarray(mean, float), np.asarray(std, float)
    const = -np.sum(np.log(s)) - 0.5 * m.size * np.log(2 * np.pi)

    def logprior(x):
        x = np.asarray(x, float)
        return const - 0.5 * np.sum(((x - m) / s) ** 2, axis=-1)

    return logprior


class LogPosterior:
    """log posterior = loglik + logprior, -inf outside ``bounds`` (lower, upper)."""

    def __init__(self, loglik: Callable, logprior: Callable, bounds=None):
        self.loglik, self.logprior = loglik, logprior
        self.bounds = (
            None if bounds is None else (np.asarray(bounds[0], float), np.asarray(bounds[1], float))
        )

    def _inside(self, x: np.ndarray) -> np.ndarray:
        if self.bounds is None:
            return np.ones(x.shape[:-1], bool)
        return np.all((x >= self.bounds[0]) & (x <= self.bounds[1]), axis=-1)

    def __call__(self, theta: np.ndarray) -> float:
        theta = np.asarray(theta, float)
        if not self._inside(theta):
            return -np.inf
        lp = float(self.logprior(theta))
        if not np.isfinite(lp):
            return -np.inf
        ll = float(self.loglik(theta))
        return lp + ll if np.isfinite(ll) else -np.inf

    def batch(self, thetas: np.ndarray) -> np.ndarray:
        thetas = np.atleast_2d(np.asarray(thetas, float))
        out = np.full(thetas.shape[0], -np.inf)
        ok = self._inside(thetas)
        lp = np.asarray(self.logprior(thetas), float)
        ok &= np.isfinite(lp)
        if ok.any():
            if hasattr(self.loglik, "log_prob_batch"):
                ll = self.loglik.log_prob_batch(thetas[ok])
            else:
                ll = np.array([self.loglik(t) for t in thetas[ok]])
            out[ok] = np.where(np.isfinite(ll), lp[ok] + ll, -np.inf)
        return out
