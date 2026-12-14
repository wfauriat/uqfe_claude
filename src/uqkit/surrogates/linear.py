"""Baseline regressors: linear / quadratic least squares and the mean predictor."""

from __future__ import annotations

import numpy as np


class MeanPredictor:
    """Predicts the training mean; std is the training standard deviation."""

    def fit(self, X, y) -> MeanPredictor:
        y = np.asarray(y, dtype=float)
        self._1d = y.ndim == 1
        self.mean_ = y.mean(axis=0)
        self.std_ = y.std(axis=0, ddof=1) if len(y) > 1 else np.zeros_like(self.mean_)
        return self

    def predict(self, X, return_std: bool = False):
        n = np.atleast_2d(X).shape[0]
        mu = np.broadcast_to(self.mean_, (n,) + np.shape(self.mean_)).copy()
        if return_std:
            return mu, np.broadcast_to(self.std_, mu.shape).copy()
        return mu


class LinearRegression:
    """Least squares on [1, x] (and optionally x_i x_j, i<=j); optional ridge.

    ``return_std`` gives the homoscedastic residual standard deviation (dof corrected).
    """

    def __init__(self, quadratic: bool = False, ridge: float = 0.0) -> None:
        self.quadratic = quadratic
        self.ridge = ridge

    def _features(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        cols = [np.ones((X.shape[0], 1)), (X - self.mu_) / self.sc_]
        if self.quadratic:
            Z = (X - self.mu_) / self.sc_
            i, j = np.triu_indices(X.shape[1])
            cols.append(Z[:, i] * Z[:, j])
        return np.hstack(cols)

    def fit(self, X, y) -> LinearRegression:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        y = np.asarray(y, dtype=float)
        self.mu_ = X.mean(axis=0)
        self.sc_ = np.where(X.std(axis=0) > 0, X.std(axis=0), 1.0)
        Phi = self._features(X)
        if self.ridge > 0:
            R = self.ridge * np.eye(Phi.shape[1])
            R[0, 0] = 0
            self.coef_ = np.linalg.solve(Phi.T @ Phi + R, Phi.T @ y)
        else:
            self.coef_ = np.linalg.lstsq(Phi, y, rcond=None)[0]
        res = y - Phi @ self.coef_
        dof = max(Phi.shape[0] - Phi.shape[1], 1)
        self.sigma_ = np.sqrt((res**2).sum(axis=0) / dof)
        return self

    def predict(self, X, return_std: bool = False):
        mu = self._features(X) @ self.coef_
        if return_std:
            return mu, np.broadcast_to(self.sigma_, mu.shape).copy()
        return mu
