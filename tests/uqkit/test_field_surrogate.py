import numpy as np

from uqkit.reduction import WeightedPOD
from uqkit.surrogates import (
    FieldSurrogate,
    GaussianProcess,
    LinearRegression,
    MeanPredictor,
    cross_validate_field,
)


def _field_data(n, seed):
    rng = np.random.default_rng(seed)
    s = np.sort(np.r_[np.linspace(0, 1, 60) ** 2, 0.5])
    w = np.gradient(s)
    th = rng.uniform(0, 1, (n, 2))
    F = np.sin(np.pi * s[None] * (1 + th[:, :1])) + th[:, 1:] * np.exp(-3 * s[None])
    return th, F, np.diag(w)


def test_field_surrogate_q2_and_std():
    X, F, W = _field_data(60, 0)
    Xt, Ft, _ = _field_data(80, 1)
    fs = FieldSurrogate(WeightedPOD(W), lambda: GaussianProcess(n_restarts=2), energy=0.99999)
    fs.fit(X, F)
    mu, sd = fs.predict(Xt, return_std=True)
    assert mu.shape == sd.shape == Ft.shape
    err = np.einsum("ij,jk,ik->i", Ft - mu, W, Ft - mu).sum()
    tot = np.einsum("ij,jk,ik->i", Ft - Ft.mean(0), W, Ft - Ft.mean(0)).sum()
    assert 1 - err / tot > 0.99
    assert fs.predict_coeffs(Xt).shape == (80, fs.reducer_.n_modes_)


def test_cross_validate_field_and_baselines():
    X, F, W = _field_data(50, 2)
    fac = lambda: FieldSurrogate(WeightedPOD(W), lambda: GaussianProcess(n_restarts=1), n_modes=4)  # noqa: E731
    cv = cross_validate_field(fac, X, F, W=W, k=5)
    assert cv["q2_w"] > 0.99
    base = cross_validate_field(
        lambda: FieldSurrogate(WeightedPOD(W), MeanPredictor, n_modes=4), X, F, W=W, k=5
    )
    assert base["q2_w"] < 0.1
    lin = cross_validate_field(
        lambda: FieldSurrogate(WeightedPOD(W), lambda: LinearRegression(True), n_modes=4),
        X,
        F,
        W=W,
        k=5,
    )
    assert lin["q2_w"] < cv["q2_w"]
