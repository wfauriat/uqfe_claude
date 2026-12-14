"""Gaussian-process regression (own implementation).

Model: y(x) = h(x)^T beta + sigma^2-scaled GP with correlation R(x, x'; ell) and nugget tau
(K = sigma^2 (R + tau I)).  Mean coefficients beta are handled by generalised least squares
(universal kriging) and sigma^2 is profiled out; the concentrated log marginal likelihood in
(log ell, log tau) is maximised with analytic gradients (L-BFGS-B, multi-start).  Kernels:
Matern-5/2 and squared exponential (Rasmussen & Williams 2006, ch. 2, 4, 5).  Universal-kriging
variance includes the beta-estimation term (Santner et al. 2003, §4.1).  Closed-form leave-one-out
follows Dubrule (1983): e_i = (P y)_i / P_ii, var_i = sigma^2 / P_ii with
P = R~^-1 - R~^-1 H (H^T R~^-1 H)^-1 H^T R~^-1.

Inputs are scaled to the unit box of the training data and outputs standardised (switchable).
``noise`` is the nugget ratio tau (noise variance / signal variance).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize

_JITTER = 1e-10


def _corr_and_z(D2: np.ndarray, ell: np.ndarray, kernel: str, ard: bool):
    """Correlation matrix and per-dim scaled squared distances Z (n, n, d_or_1)."""
    Z = D2 / ell**2 if ard else D2.sum(-1, keepdims=True) / ell**2
    r2 = Z.sum(-1)
    if kernel == "matern52":
        u = np.sqrt(5.0 * r2)
        e = np.exp(-u)
        return (1 + u + 5.0 * r2 / 3.0) * e, Z, (5.0 / 3.0) * (1 + u) * e
    if kernel == "rbf":
        k = np.exp(-0.5 * r2)
        return k, Z, k
    raise ValueError(f"unknown kernel {kernel!r}")


def _cross_corr(A: np.ndarray, B: np.ndarray, ell: np.ndarray, kernel: str, ard: bool):
    D2 = (A[:, None, :] - B[None, :, :]) ** 2
    return _corr_and_z(D2, ell, kernel, ard)[0]


class _GP1:
    """Single-output GP on already-scaled data."""

    def __init__(self, kernel, ard, mean, noise, n_restarts, seed, hyper):
        self.kernel, self.ard, self.mean_kind = kernel, ard, mean
        self.noise, self.n_restarts, self.seed, self.hyper = noise, n_restarts, seed, hyper

    def _H(self, X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        if self.mean_kind == "zero":
            return np.zeros((n, 0))
        if self.mean_kind == "constant":
            return np.ones((n, 1))
        return np.hstack([np.ones((n, 1)), X])

    def _nll(self, theta, D2, y, H, nl, fit_tau, tau0):
        n = y.size
        ell = np.exp(theta[:nl])
        tau = (np.exp(theta[nl]) if fit_tau else tau0) + _JITTER
        R, Z, dkz = _corr_and_z(D2, ell, self.kernel, self.ard)
        Rt = R + tau * np.eye(n)
        try:
            L = cholesky(Rt, lower=True)
        except np.linalg.LinAlgError:
            return 1e25, np.zeros_like(theta)
        if H.shape[1]:
            KiH = cho_solve((L, True), H)
            beta = np.linalg.solve(H.T @ KiH, KiH.T @ y)
            r = y - H @ beta
        else:
            r = y
        a = cho_solve((L, True), r)
        s2 = max(r @ a / n, 1e-300)
        nll = 0.5 * n * np.log(s2) + np.log(np.diag(L)).sum()
        Rinv = cho_solve((L, True), np.eye(n))
        aa = np.outer(a, a)
        W = -0.5 * aa / s2 + 0.5 * Rinv
        g = np.empty_like(theta)
        # dR/dlog ell_d = dkz * Z_d  (both kernels)
        g[:nl] = np.einsum("ij,ijd->d", W * dkz, Z)
        if fit_tau:
            g[nl] = tau * np.trace(W)
        return nll, g

    def fit(self, X: np.ndarray, y: np.ndarray):
        n, d = X.shape
        self.X, self.y = X, y
        H = self._H(X)
        nl = d if self.ard else 1
        D2 = (X[:, None, :] - X[None, :, :]) ** 2
        fit_tau = self.noise == "fit"
        tau0 = 0.0 if fit_tau else (1e-8 if self.noise is None else float(self.noise))
        if self.hyper is not None:
            ell = np.broadcast_to(np.asarray(self.hyper["lengthscale"], float), (nl,)).copy()
            tau = float(self.hyper.get("tau", tau0))
            best = np.log(ell)
            if fit_tau:
                best = np.append(best, np.log(max(tau, 1e-12)))
            else:
                tau0 = tau
        else:
            lo = np.log(1e-2) * np.ones(nl)
            hi = np.log(1e2) * np.ones(nl)
            bounds = list(zip(lo, hi, strict=True))
            if fit_tau:
                bounds.append((np.log(1e-8), np.log(1.0)))
            rng = np.random.default_rng(self.seed)
            best, fbest = None, np.inf
            for i in range(max(self.n_restarts, 1)):
                th = np.log(rng.uniform(0.1, 1.5, nl)) if i else np.log(np.full(nl, 0.5))
                if fit_tau:
                    th = np.append(th, np.log(1e-4 if i == 0 else 10 ** rng.uniform(-6, -1)))
                try:
                    res = minimize(
                        self._nll,
                        th,
                        args=(D2, y, H, nl, fit_tau, tau0),
                        jac=True,
                        method="L-BFGS-B",
                        bounds=bounds,
                    )
                except (np.linalg.LinAlgError, ValueError):
                    continue
                if res.fun < fbest:
                    best, fbest = res.x, res.fun
            if best is None:
                best = np.append(np.log(np.full(nl, 0.5)), np.log(1e-4) if fit_tau else [])
        self.ell = np.exp(best[:nl])
        self.tau = (np.exp(best[nl]) if fit_tau else tau0) + _JITTER
        R = _corr_and_z(D2, self.ell, self.kernel, self.ard)[0]
        Rt = R + self.tau * np.eye(n)
        self.L = cholesky(Rt, lower=True)
        self.H = H
        if H.shape[1]:
            self.LiH = solve_triangular(self.L, H, lower=True)
            self.A = self.LiH.T @ self.LiH
            Liy = solve_triangular(self.L, y, lower=True)
            self.beta = np.linalg.solve(self.A, self.LiH.T @ Liy)
            r = y - H @ self.beta
        else:
            self.beta = np.zeros(0)
            r = y
        self.alpha = cho_solve((self.L, True), r)
        s2 = r @ self.alpha / n
        if self.hyper is not None and "variance" in self.hyper:
            s2 = float(self.hyper["variance"])
        self.s2 = max(s2, 1e-300)
        return self

    def _terms(self, Xs):
        Ks = _cross_corr(Xs, self.X, self.ell, self.kernel, self.ard)
        v = solve_triangular(self.L, Ks.T, lower=True)  # (n, m)
        mean = self._H(Xs) @ self.beta + Ks @ self.alpha
        U = None
        if self.H.shape[1]:
            U = self._H(Xs) - v.T @ self.LiH
        return mean, v, U

    def predict(self, Xs, return_std, include_noise):
        mean, v, U = self._terms(Xs)
        if not return_std:
            return mean, None
        var = 1.0 - np.einsum("ij,ij->j", v, v)
        if U is not None:
            var = var + np.einsum("ij,ij->i", U @ np.linalg.inv(self.A), U)
        if include_noise:
            var = var + self.tau
        return mean, np.sqrt(np.clip(self.s2 * var, 0, None))

    def cov(self, Xs, include_noise=False):
        mean, v, U = self._terms(Xs)
        C = _cross_corr(Xs, Xs, self.ell, self.kernel, self.ard) - v.T @ v
        if U is not None:
            C = C + U @ np.linalg.solve(self.A, U.T)
        if include_noise:
            C = C + self.tau * np.eye(C.shape[0])
        return mean, self.s2 * 0.5 * (C + C.T)

    def loo(self):
        n = self.y.size
        Rinv = cho_solve((self.L, True), np.eye(n))
        P = Rinv
        if self.H.shape[1]:
            RH = Rinv @ self.H
            P = Rinv - RH @ np.linalg.solve(self.H.T @ RH, RH.T)
        e = (P @ self.y) / np.diag(P)
        return self.y - e, self.s2 / np.diag(P)


class GaussianProcess:
    """GP regressor, ``fit(X, y)`` / ``predict(X, return_std)``; y (n,) or (n, p).

    Parameters
    ----------
    kernel : "matern52" | "rbf"
    ard : one length-scale per input (True) or isotropic
    mean : "constant" | "zero" | "linear" (universal kriging, GLS)
    noise : "fit" (nugget ratio optimised) | float (fixed nugget ratio) | None (1e-8 jitter)
    n_restarts : number of L-BFGS-B starts
    scale_inputs, standardize : switch off the internal unit-box / standardisation
    hyper : dict(lengthscale, tau[, variance]) to skip optimisation (testing / reuse)
    Multi-output: independent GPs per column (each with its own hyperparameters).
    """

    def __init__(
        self,
        kernel: str = "matern52",
        ard: bool = True,
        mean: str = "constant",
        noise="fit",
        n_restarts: int = 5,
        seed: int = 0,
        scale_inputs: bool = True,
        standardize: bool = True,
        hyper: dict | None = None,
    ) -> None:
        if mean not in ("constant", "zero", "linear"):
            raise ValueError(f"unknown mean {mean!r}")
        self.kernel, self.ard, self.mean, self.noise = kernel, ard, mean, noise
        self.n_restarts, self.seed = n_restarts, seed
        self.scale_inputs, self.standardize, self.hyper = scale_inputs, standardize, hyper

    def _sx(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return (X - self.xmin_) / self.xspan_

    def fit(self, X, y) -> GaussianProcess:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)
        self._1d = y.ndim == 1
        Y = y[:, None] if self._1d else y
        if self.scale_inputs:
            self.xmin_ = X.min(axis=0)
            span = X.max(axis=0) - self.xmin_
            self.xspan_ = np.where(span > 0, span, 1.0)
        else:
            self.xmin_, self.xspan_ = np.zeros(X.shape[1]), np.ones(X.shape[1])
        if self.standardize:
            self.ymu_ = Y.mean(axis=0)
            sd = Y.std(axis=0)
            self.ysd_ = np.where(sd > 0, sd, 1.0)
        else:
            self.ymu_, self.ysd_ = np.zeros(Y.shape[1]), np.ones(Y.shape[1])
        Xs, Ys = self._sx(X), (Y - self.ymu_) / self.ysd_
        self.models_ = [
            _GP1(
                self.kernel, self.ard, self.mean, self.noise, self.n_restarts, self.seed, self.hyper
            ).fit(Xs, Ys[:, j])
            for j in range(Y.shape[1])
        ]
        return self

    def _out(self, A):
        A = np.stack(A, axis=1)
        return A[:, 0] if self._1d else A

    @property
    def lengthscales_(self) -> np.ndarray:
        """Length-scales in input units, (p, d) (or (p, 1) if isotropic)."""
        return np.array(
            [m.ell * (self.xspan_ if self.ard else self.xspan_.mean()) for m in self.models_]
        )

    def predict(self, X, return_std: bool = False, include_noise: bool = False):
        Xs = self._sx(X)
        res = [m.predict(Xs, return_std, include_noise) for m in self.models_]
        mu = self._out([r[0] * s + c for r, s, c in zip(res, self.ysd_, self.ymu_, strict=True)])
        if not return_std:
            return mu
        sd = self._out([r[1] * s for r, s in zip(res, self.ysd_, strict=True)])
        return mu, sd

    def predict_cov(self, X, include_noise: bool = False) -> np.ndarray:
        """Posterior covariance (m, m), or (p, m, m) for multi-output."""
        Xs = self._sx(X)
        C = np.stack(
            [
                m.cov(Xs, include_noise)[1] * s**2
                for m, s in zip(self.models_, self.ysd_, strict=True)
            ]
        )
        return C[0] if self._1d else C

    def loo(self):
        """Closed-form LOO (means, variances) at the fitted hyperparameters (Dubrule 1983)."""
        res = [m.loo() for m in self.models_]
        mu = self._out([r[0] * s + c for r, s, c in zip(res, self.ysd_, self.ymu_, strict=True)])
        var = self._out([r[1] * s**2 for r, s in zip(res, self.ysd_, strict=True)])
        return mu, var

    def sample_y(self, X, n_samples: int = 1, seed: int = 0, include_noise: bool = False):
        """Posterior samples: (n_samples, m) or (n_samples, m, p)."""
        rng = np.random.default_rng(seed)
        Xs = self._sx(X)
        out = []
        for m, s, c in zip(self.models_, self.ysd_, self.ymu_, strict=True):
            mu, C = m.cov(Xs, include_noise)
            w, V = np.linalg.eigh(C)
            A = V * np.sqrt(np.clip(w, 0, None))
            Z = rng.standard_normal((n_samples, mu.size))
            out.append((mu + Z @ A.T) * s + c)
        S = np.stack(out, axis=-1)
        return S[..., 0] if self._1d else S
