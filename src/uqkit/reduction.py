"""Weighted proper orthogonal decomposition (POD) of snapshot ensembles.

Given snapshots ``F`` (n, m) (rows = samples, columns = nodal values) and a symmetric positive
definite weight matrix ``W`` (m, m) (e.g. an FE mass matrix), the centred snapshots are expanded
on W-orthonormal modes ``Phi`` (m, k), ``Phi^T W Phi = I``, that minimise the mean squared
W-norm reconstruction error (Sirovich 1987, method of snapshots; Volkwein 2011 for the weighted
formulation).  Method of snapshots: eigen-decompose ``K = Fc W Fc^T`` (n, n); modes are
``Phi = Fc^T V / sqrt(lambda)``.  Alternative for small m: with ``W = L L^T`` take the SVD of
``Fc L`` and map back with ``L^{-T}``.  The sum of discarded eigenvalues equals the total squared
W-norm reconstruction error of the training snapshots.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp


class WeightedPOD:
    """W-orthonormal POD.

    Parameters
    ----------
    W : None, dense (m, m) or scipy sparse SPD matrix.  None means Euclidean.
    n_modes : number of retained modes (default: all with non-negligible energy).
    energy : alternatively, smallest k such that the retained energy fraction >= ``energy``.
    method : "auto" | "snapshots" | "cholesky" (Cholesky needs dense or None W).
    """

    def __init__(
        self,
        W=None,
        n_modes: int | None = None,
        energy: float | None = None,
        method: str = "auto",
    ) -> None:
        self.W = W
        self.n_modes = n_modes
        self.energy = energy
        self.method = method

    # ----------------------------------------------------------------- helpers
    def _wmul(self, A: np.ndarray) -> np.ndarray:
        """Return A @ W for A (n, m)."""
        if self.W is None:
            return A
        if sp.issparse(self.W):
            return np.asarray((self.W @ A.T).T)
        return A @ np.asarray(self.W)

    def wnorm2(self, E: np.ndarray) -> np.ndarray:
        """Squared W-norm of each row of E (n, m)."""
        E = np.atleast_2d(E)
        return np.einsum("ij,ij->i", self._wmul(E), E)

    # --------------------------------------------------------------------- fit
    def fit(self, F: np.ndarray) -> WeightedPOD:
        F = np.atleast_2d(np.asarray(F, dtype=float))
        n, m = F.shape
        self.mean_ = F.mean(axis=0)
        Fc = F - self.mean_
        method = self.method
        if method == "auto":
            method = "cholesky" if (m <= 400 and not sp.issparse(self.W)) else "snapshots"
        if method == "cholesky":
            if sp.issparse(self.W):
                raise ValueError("cholesky route needs a dense W")
            if self.W is None:
                A, L = Fc, None
            else:
                L = sla.cholesky(np.asarray(self.W), lower=True)
                A = Fc @ L
            _, s, Vt = np.linalg.svd(A, full_matrices=False)
            lam = s**2
            Phi_all = Vt.T if L is None else sla.solve_triangular(L.T, Vt.T, lower=False)
        elif method == "snapshots":
            K = Fc @ self._wmul(Fc).T
            K = 0.5 * (K + K.T)
            lam, V = np.linalg.eigh(K)
            lam, V = lam[::-1], V[:, ::-1]
            lam = np.clip(lam, 0.0, None)
            keep = lam > lam[0] * 1e-14 if lam[0] > 0 else np.zeros_like(lam, dtype=bool)
            V, lamk = V[:, keep], lam[keep]
            Phi_all = Fc.T @ V / np.sqrt(lamk)
            lam = np.concatenate([lamk, np.zeros(lam.size - lamk.size)])
        else:
            raise ValueError(f"unknown method {method!r}")
        r = int(np.sum(lam > (lam[0] * 1e-14 if lam[0] > 0 else 0)))
        r = min(r, Phi_all.shape[1])
        self.eigenvalues_ = lam  # all (n or min(n,m)) eigenvalues, descending
        total = lam.sum()
        cum = np.cumsum(lam) / total if total > 0 else np.ones_like(lam)
        if self.n_modes is not None:
            k = min(int(self.n_modes), r)
        elif self.energy is not None:
            k = int(min(np.searchsorted(cum, self.energy - 1e-15) + 1, r))
        else:
            k = r
        k = max(k, 1) if r > 0 else 0
        self.modes_ = Phi_all[:, :k]
        self.n_modes_ = k
        self.total_energy_ = total
        self.explained_energy_ratio_ = cum
        return self

    @property
    def explained_energy(self) -> float:
        """Fraction of the total (W-norm) variance captured by the retained modes."""
        if self.total_energy_ <= 0:
            return 1.0
        return float(self.eigenvalues_[: self.n_modes_].sum() / self.total_energy_)

    # --------------------------------------------------------------- transforms
    def transform(self, F: np.ndarray) -> np.ndarray:
        """Coefficients ``(F - mean) W Phi`` (n, k)."""
        F = np.atleast_2d(np.asarray(F, dtype=float))
        return self._wmul(F - self.mean_) @ self.modes_

    def inverse_transform(self, coeffs: np.ndarray) -> np.ndarray:
        coeffs = np.atleast_2d(coeffs)
        return self.mean_ + coeffs @ self.modes_.T

    def reconstruction_error(self, F: np.ndarray, per_sample: bool = False):
        """Squared W-norm of ``F - reconstruct(F)``: summed over rows (or per row).

        On the training set the sum equals the sum of the discarded eigenvalues.
        """
        F = np.atleast_2d(np.asarray(F, dtype=float))
        E = F - self.inverse_transform(self.transform(F))
        e = self.wnorm2(E)
        return e if per_sample else float(e.sum())
