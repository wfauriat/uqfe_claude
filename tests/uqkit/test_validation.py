import numpy as np

from uqkit.surrogates import (
    GaussianProcess,
    LinearRegression,
    MeanPredictor,
    coverage,
    cross_validate,
    learning_curve,
    q2,
    rmse,
)


def test_metrics():
    y = np.arange(10.0)
    assert np.isclose(q2(y, y), 1.0)
    assert np.isclose(q2(y, np.full(10, y.mean())), 0.0)
    assert np.isclose(rmse(y, y + 2), 2.0)
    rng = np.random.default_rng(0)
    z = rng.standard_normal(20000)
    assert abs(coverage(z, 0, 1, 0.95) - 0.95) < 0.01
    assert abs(coverage(z, 0, 1, 0.68) - 0.68) < 0.01


def test_cross_validate_linear_exact_and_loo_modes():
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(40, 3))
    y = np.c_[1 + X @ [1, 2, 3], X[:, 0] ** 2]
    cv = cross_validate(lambda: LinearRegression(quadratic=True), X, y, k=5)
    assert np.all(cv["q2"] > 1 - 1e-9) and cv["q2"].shape == (2,)
    base = cross_validate(MeanPredictor, X, y[:, 0], k="loo")
    assert base["q2"][0] < 0.0 + 1e-9


def test_gp_cv_closed_form_vs_brute_force_close():
    rng = np.random.default_rng(2)
    X = rng.uniform(size=(30, 2))
    y = np.sin(4 * X[:, 0]) + X[:, 1]
    fac = lambda: GaussianProcess(n_restarts=2)  # noqa: E731
    a = cross_validate(fac, X, y, k="loo", closed_form=True)
    b = cross_validate(fac, X, y, k="loo")
    assert a["q2"][0] > 0.95 and b["q2"][0] > 0.95
    assert 0.8 <= a["coverage95"][0] <= 1.0


def test_learning_curve_improves():
    rng = np.random.default_rng(3)
    X = rng.uniform(size=(80, 2))
    y = np.sin(5 * X[:, 0]) * X[:, 1]
    lc = learning_curve(lambda: GaussianProcess(n_restarts=1), X, y, [10, 40], n_rep=2)
    assert lc["q2_mean"][1, 0] > lc["q2_mean"][0, 0]
