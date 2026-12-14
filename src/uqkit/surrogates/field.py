"""Field surrogate: reduced-basis (POD) coefficients regressed independently.

``FieldSurrogate`` fits a :class:`~uqkit.reduction.WeightedPOD`, then one scalar regressor
(from ``regressor_factory()``) per retained coefficient.  The field mean is the POD
reconstruction of the predicted coefficients.  The pointwise std assumes the coefficient
prediction errors are independent across modes:
``var(x) = sum_k sigma_k^2 Phi_k(x)^2``; it excludes the POD truncation error.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

import numpy as np

from uqkit.reduction import WeightedPOD


class FieldSurrogate:
    def __init__(
        self,
        reducer: WeightedPOD,
        regressor_factory: Callable[[], object],
        n_modes: int | None = None,
        energy: float | None = None,
    ) -> None:
        self.reducer = reducer
        self.regressor_factory = regressor_factory
        self.n_modes = n_modes
        self.energy = energy

    def fit(self, X, F) -> FieldSurrogate:
        red = copy.copy(self.reducer)
        if self.n_modes is not None:
            red.n_modes, red.energy = self.n_modes, None
        elif self.energy is not None:
            red.n_modes, red.energy = None, self.energy
        self.reducer_ = red.fit(F)
        C = self.reducer_.transform(F)
        self.regressors_ = [self.regressor_factory().fit(X, C[:, k]) for k in range(C.shape[1])]
        return self

    def predict_coeffs(self, X, return_std: bool = False):
        res = [r.predict(X, return_std=return_std) for r in self.regressors_]
        if return_std:
            return (np.stack([r[0] for r in res], axis=1), np.stack([r[1] for r in res], axis=1))
        return np.stack(res, axis=1)

    def predict(self, X, return_std: bool = False):
        if not return_std:
            return self.reducer_.inverse_transform(self.predict_coeffs(X))
        mu, sd = self.predict_coeffs(X, return_std=True)
        field = self.reducer_.inverse_transform(mu)
        std = np.sqrt((sd**2) @ (self.reducer_.modes_**2).T)
        return field, std
