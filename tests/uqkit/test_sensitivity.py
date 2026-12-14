"""Known-answer tests for Sobol' and Morris sensitivity (Ishigami, Sobol g-function)."""

import numpy as np

from uqkit.sensitivity import morris_indices, sobol_from_saltelli, sobol_indices
from uqkit.testfunctions import ishigami, ishigami_sobol, sobol_g, sobol_g_sobol


def _within(res, S, ST, widen=1.5, floor=0.02):
    for est, conf, ref in ((res.S, res.S_conf, S), (res.ST, res.ST_conf, ST)):
        half = np.maximum(widen * (conf[1] - conf[0]) / 2, floor)
        assert np.all(np.abs(est - ref) <= half), (est, ref)


def test_ishigami_sobol():
    S, ST, V = ishigami_sobol()
    res = sobol_indices(ishigami, lambda U: -np.pi + 2 * np.pi * U, 3, n=2**13, seed=1)
    _within(res, S, ST)
    assert abs(res.var - V) / V < 0.05
    assert res.n_dropped == 0


def test_g_function_sobol():
    a = np.array([0.0, 1.0, 4.5, 9.0])
    S, ST, _ = sobol_g_sobol(a)
    res = sobol_indices(lambda X: sobol_g(X, a), lambda U: U, 4, n=2**13, seed=2)
    _within(res, S, ST)


def test_vector_output_matches_scalar_and_nan_drop():
    f = lambda X: np.stack([ishigami(X), ishigami(X, a=5.0), 2 * ishigami(X)], axis=1)  # noqa: E731
    r = sobol_indices(f, lambda U: -np.pi + 2 * np.pi * U, 3, n=2**10, seed=3, n_boot=20)
    r0 = sobol_indices(ishigami, lambda U: -np.pi + 2 * np.pi * U, 3, n=2**10, seed=3, n_boot=20)
    assert r.S.shape == (3, 3)
    np.testing.assert_allclose(r.S[:, 0], r0.S)
    np.testing.assert_allclose(r.ST[:, 2], r0.ST)
    np.testing.assert_allclose(r.S[:, 0], r.S[:, 2])
    # NaN handling
    rng = np.random.default_rng(0)
    n, d = 512, 3
    yA, yB, yAB = rng.random(n), rng.random(n), rng.random((d, n))
    yAB[1, 5] = np.nan
    yA[7] = np.nan
    out = sobol_from_saltelli(yA, yB, yAB, n_boot=10)
    assert out.n_dropped == 2 and out.n_used == n - 2


def make_trajectories(r, d, levels=8, seed=0):
    """Test helper: Morris trajectories on a p-level grid in [0,1]^d."""
    rng = np.random.default_rng(seed)
    delta = levels / (2 * (levels - 1))
    T = np.empty((r, d + 1, d))
    for k in range(r):
        x = rng.integers(0, levels // 2, d) / (levels - 1)
        T[k, 0] = x
        for step, i in enumerate(rng.permutation(d)):
            x = x.copy()
            x[i] += (
                delta if rng.random() < 0.5 and x[i] + delta <= 1 or x[i] - delta < 0 else -delta
            )
            T[k, step + 1] = x
    return T, delta


def test_morris_ishigami():
    T, delta = make_trajectories(60, 3)
    Y = ishigami(-np.pi + 2 * np.pi * T.reshape(-1, 3)).reshape(60, 4)
    res = morris_indices(T * 2 * np.pi, Y)  # physical-unit steps
    assert res.mu_star[2] > 0
    assert res.sigma[2] > 0.5 * res.sigma.max() or res.sigma[2] > res.mu_star[2] * 0.8
    assert res.mu_star[1] > res.mu_star[2] * 0.5
    assert np.all(res.mu_star_conf[0] <= res.mu_star) and np.all(res.mu_star <= res.mu_star_conf[1])
    # linear function: exact EEs
    c = np.array([1.0, -2.0, 0.0])
    r2 = morris_indices(T, T @ c, delta=None)
    np.testing.assert_allclose(r2.mu, c, atol=1e-9)
    np.testing.assert_allclose(r2.sigma, 0, atol=1e-9)
