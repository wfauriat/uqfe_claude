"""Polynomial chaos expansion (own implementation).

Orthonormal univariate bases: Legendre on [-1, 1] w.r.t. the uniform density,
psi_n = sqrt(2n+1) P_n; probabilists' Hermite w.r.t. N(0, 1), psi_n = He_n / sqrt(n!)
(Xiu & Karniadakis 2002).  Multi-index sets: total degree |alpha|_1 <= p, optionally hyperbolic
truncation |alpha|_q <= p, q < 1 (Blatman & Sudret 2011).  Coefficients by least squares with
closed-form leave-one-out error  e_i = r_i / (1 - h_ii)  (Blatman & Sudret 2010), degree selection
by minimal LOO error, and a sparse fit by orthogonal matching pursuit with LOO model selection.
Sobol' indices from the coefficients (Sudret 2008).

Inputs must already be in germ coordinates (see :func:`uniform_to_germ`).
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


def uniform_to_germ(X: np.ndarray, lower, upper) -> np.ndarray:
    """Map uniform inputs on [lower, upper] to the Legendre germ on [-1, 1]."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    return 2.0 * (np.asarray(X, float) - lower) / (upper - lower) - 1.0


def univariate_basis(x: np.ndarray, degree: int, germ: str) -> np.ndarray:
    """Orthonormal polynomials of degrees 0..degree at x (n,) -> (n, degree + 1)."""
    x = np.asarray(x, dtype=float)
    out = np.empty((x.size, degree + 1))
    out[:, 0] = 1.0
    if degree >= 1:
        out[:, 1] = x
    if germ == "legendre":
        for n in range(1, degree):
            out[:, n + 1] = ((2 * n + 1) * x * out[:, n] - n * out[:, n - 1]) / (n + 1)
        out *= np.sqrt(2 * np.arange(degree + 1) + 1.0)
    elif germ == "hermite":
        for n in range(1, degree):
            out[:, n + 1] = x * out[:, n] - n * out[:, n - 1]
        fact = np.cumprod(np.maximum(np.arange(degree + 1), 1)).astype(float)
        out /= np.sqrt(fact)
    else:
        raise ValueError(f"unknown germ {germ!r}")
    return out


def multi_indices(d: int, degree: int, q: float = 1.0) -> np.ndarray:
    """Total-degree (q=1) or hyperbolic (q<1) multi-index set, shape (P, d), graded order."""
    rows: list[tuple[int, ...]] = []

    def rec(prefix: tuple[int, ...], left: int) -> None:
        if len(prefix) == d:
            rows.append(prefix)
            return
        for a in range(left + 1):
            rec(prefix + (a,), left - a)

    rec((), degree)
    A = np.array(rows, dtype=int)
    if q < 1.0:
        A = A[(A.astype(float) ** q).sum(axis=1) ** (1.0 / q) <= degree + 1e-9]
    order = np.lexsort(A.T[::-1])
    A = A[order]
    return A[np.argsort(A.sum(axis=1), kind="stable")]


def design_matrix(X: np.ndarray, alphas: np.ndarray, germs: list[str]) -> np.ndarray:
    X = np.atleast_2d(X)
    pmax = int(alphas.max()) if alphas.size else 0
    Psi = np.ones((X.shape[0], alphas.shape[0]))
    for j in range(alphas.shape[1]):
        B = univariate_basis(X[:, j], pmax, germs[j])
        Psi *= B[:, alphas[:, j]]
    return Psi


class SobolIndices(NamedTuple):
    first: np.ndarray
    total: np.ndarray


def _ls_loo(Psi: np.ndarray, y: np.ndarray):
    """Least squares with closed-form LOO. Returns coef, relative LOO error."""
    Q, R = np.linalg.qr(Psi)
    coef = np.linalg.solve(R, Q.T @ y)
    h = np.einsum("ij,ij->i", Q, Q)
    res = y - Psi @ coef
    loo = res / np.clip(1 - h, 1e-12, None)[:, None]
    var = y.var(axis=0)
    err = (loo**2).mean(axis=0) / np.where(var > 0, var, 1.0)
    return coef, float(err.mean())


class PolynomialChaos:
    """Orthonormal PCE.

    Parameters
    ----------
    germs : "legendre" | "hermite" or a per-dimension list of these
    degree : int, or "auto" (choose 1..max_degree by minimal LOO error)
    q : hyperbolic norm parameter (1 = total degree)
    method : "ls" least squares | "omp" sparse (orthogonal matching pursuit + LOO selection)
    """

    def __init__(
        self,
        germs="legendre",
        degree="auto",
        max_degree: int = 10,
        q: float = 1.0,
        method: str = "ls",
    ) -> None:
        self.germs, self.degree, self.max_degree = germs, degree, max_degree
        self.q, self.method = q, method

    def _fit_degree(self, Xg, Y, p):
        A = multi_indices(Xg.shape[1], p, self.q)
        Psi = design_matrix(Xg, A, self._germs)
        n = Xg.shape[0]
        if self.method == "ls":
            if A.shape[0] >= n:
                return None
            coef, err = _ls_loo(Psi, Y)
            return A, coef, err
        return self._omp(A, Psi, Y)

    def _omp(self, A, Psi, Y):
        n, P = Psi.shape
        nrm = np.linalg.norm(Psi, axis=0)
        Pn = Psi / nrm
        active = [0]  # constant term first
        best = (np.inf, None, None)
        res = Y - Psi[:, active] @ np.linalg.lstsq(Psi[:, active], Y, rcond=None)[0]
        since_best = 0
        for _ in range(min(P, n - 2) - 1):
            corr = np.abs(Pn.T @ res).sum(axis=1)
            corr[active] = -1
            active.append(int(np.argmax(corr)))
            c, err = _ls_loo(Psi[:, active], Y)
            res = Y - Psi[:, active] @ c
            if err < best[0]:
                best, since_best = (err, list(active), c), 0
            else:
                since_best += 1
                if since_best >= 15:
                    break
        if best[1] is None:
            c, err = _ls_loo(Psi[:, [0]], Y)
            best = (err, [0], c)
        err, idx, c = best
        coef = np.zeros((P, Y.shape[1]))
        coef[idx] = c
        return A, coef, err

    def fit(self, X, y) -> PolynomialChaos:
        Xg = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)
        self._1d = y.ndim == 1
        Y = y[:, None] if self._1d else y
        d = Xg.shape[1]
        self._germs = [self.germs] * d if isinstance(self.germs, str) else list(self.germs)
        degs = range(1, self.max_degree + 1) if self.degree == "auto" else [int(self.degree)]
        best = None
        for p in degs:
            r = self._fit_degree(Xg, Y, p)
            if r is None:
                break
            if best is None or r[2] < best[2]:
                best = (*r, p)
        if best is None:
            raise ValueError("not enough samples for the requested PCE degree")
        self.alphas_, self.coef_, self.loo_error_, self.degree_ = best
        self.loo_mse_ = self.loo_error_ * Y.var(axis=0)
        return self

    def predict(self, X, return_std: bool = False):
        Xg = np.atleast_2d(np.asarray(X, dtype=float))
        out = design_matrix(Xg, self.alphas_, self._germs) @ self.coef_
        mu = out[:, 0] if self._1d else out
        if return_std:
            sd = np.sqrt(self.loo_mse_)  # homoscedastic LOO-based estimate
            return mu, np.broadcast_to(sd[0] if self._1d else sd, mu.shape).copy()
        return mu

    def _nonconst(self) -> np.ndarray:
        return self.alphas_.sum(axis=1) > 0

    def mean(self):
        m = self.coef_[0]
        return float(m[0]) if self._1d else m

    def variance(self):
        v = (self.coef_[self._nonconst()] ** 2).sum(axis=0)
        return float(v[0]) if self._1d else v

    def sobol_indices(self) -> SobolIndices:
        """First-order and total Sobol' indices from the coefficients (Sudret 2008)."""
        a, c2 = self.alphas_, self.coef_**2
        nz = a > 0
        var = c2[self._nonconst()].sum(axis=0)
        var = np.where(var > 0, var, np.nan)
        d = a.shape[1]
        S = np.empty((d, c2.shape[1]))
        ST = np.empty_like(S)
        for i in range(d):
            only = nz[:, i] & (nz.sum(axis=1) == 1)
            S[i] = c2[only].sum(axis=0) / var
            ST[i] = c2[nz[:, i]].sum(axis=0) / var
        return SobolIndices(S[:, 0], ST[:, 0]) if self._1d else SobolIndices(S, ST)
