import numpy as np
from scipy.stats import qmc

from uqkit.surrogates.gp import GaussianProcess
from uqkit.testfunctions import branin, ishigami


def _branin_data(n, seed):
    U = qmc.Sobol(2, seed=seed).random(n)
    X = np.c_[-5 + 15 * U[:, 0], 15 * U[:, 1]]
    return X, branin(X)


def test_interpolates_noise_free():
    X, y = _branin_data(32, 0)
    gp = GaussianProcess(noise=1e-8, n_restarts=3).fit(X, y)
    assert np.allclose(gp.predict(X), y, atol=1e-3 * y.std())


def test_branin_accuracy_and_calibration():
    X, y = _branin_data(64, 0)
    Xt, yt = _branin_data(256, 1)
    gp = GaussianProcess(noise="fit", n_restarts=4).fit(X, y)
    mu, sd = gp.predict(Xt, return_std=True)
    assert 1 - ((yt - mu) ** 2).sum() / ((yt - yt.mean()) ** 2).sum() > 0.99
    cov = (np.abs(yt - mu) <= 1.96 * sd).mean()
    assert 0.85 <= cov <= 1.0


def test_ishigami_calibration():
    rng = np.random.default_rng(0)
    X = rng.uniform(-np.pi, np.pi, (150, 3))
    Xt = rng.uniform(-np.pi, np.pi, (300, 3))
    gp = GaussianProcess(n_restarts=3).fit(X, ishigami(X))
    mu, sd = gp.predict(Xt, return_std=True)
    cov = (np.abs(ishigami(Xt) - mu) <= 1.96 * sd).mean()
    assert 0.85 <= cov <= 1.0


def test_loo_closed_form_equals_brute_force():
    rng = np.random.default_rng(5)
    X = rng.uniform(0, 1, (18, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.05 * rng.standard_normal(18)
    hyper = {"lengthscale": [0.4, 0.7], "tau": 1e-2, "variance": 1.3}
    for mean in ("constant", "linear", "zero"):
        kw = dict(mean=mean, noise="fit", hyper=hyper, scale_inputs=False, standardize=False)
        mu_c, var_c = GaussianProcess(**kw).fit(X, y).loo()
        mu_b, var_b = np.empty(18), np.empty(18)
        for i in range(18):
            keep = np.arange(18) != i
            g = GaussianProcess(**kw).fit(X[keep], y[keep])
            m, s = g.predict(X[i : i + 1], return_std=True, include_noise=True)
            mu_b[i], var_b[i] = m[0], s[0] ** 2
        assert np.allclose(mu_c, mu_b, atol=1e-6), mean
        assert np.allclose(var_c, var_b, rtol=1e-6), mean


def test_gradient_matches_finite_differences():
    from uqkit.surrogates.gp import _GP1

    rng = np.random.default_rng(6)
    X = rng.uniform(0, 1, (15, 2))
    y = np.sin(4 * X[:, 0]) + X[:, 1]
    for kern in ("matern52", "rbf"):
        for ard in (True, False):
            gp = _GP1(kern, ard, "linear", "fit", 1, 0, None)
            D2 = (X[:, None] - X[None]) ** 2
            nl = 2 if ard else 1
            th = np.r_[np.log(np.full(nl, 0.6)), np.log(1e-3)]
            args = (D2, (y - y.mean()) / y.std(), gp._H(X), nl, True, 0.0)
            f, g = gp._nll(th, *args)
            for i in range(th.size):
                e = np.zeros_like(th)
                e[i] = 1e-6
                fd = (gp._nll(th + e, *args)[0] - gp._nll(th - e, *args)[0]) / 2e-6
                assert np.isclose(g[i], fd, rtol=1e-4, atol=1e-6)


def test_multioutput_cov_and_samples_and_sklearn_oracle():
    rng = np.random.default_rng(7)
    X = rng.uniform(0, 1, (25, 2))
    Y = np.c_[np.sin(3 * X[:, 0]), X[:, 1] ** 2]
    gp = GaussianProcess(mean="constant", n_restarts=2).fit(X, Y)
    Xt = rng.uniform(0, 1, (6, 2))
    mu, sd = gp.predict(Xt, return_std=True)
    assert mu.shape == sd.shape == (6, 2)
    C = gp.predict_cov(Xt)
    assert C.shape == (2, 6, 6)
    assert np.allclose(np.sqrt(np.diagonal(C, axis1=1, axis2=2)).T, sd, rtol=1e-6, atol=1e-8)
    S = gp.sample_y(Xt, 4)
    assert S.shape == (4, 6, 2)
    # oracle: sklearn with the same fixed hyperparameters (zero mean, no standardisation)
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern

    y = Y[:, 0]
    hyper = {"lengthscale": [0.5, 0.8], "tau": 1e-4, "variance": 1.0}
    g = GaussianProcess(mean="zero", hyper=hyper, scale_inputs=False, standardize=False).fit(X, y)
    sk = GaussianProcessRegressor(
        Matern([0.5, 0.8], nu=2.5, length_scale_bounds="fixed"),
        alpha=1e-4 + 1e-10,
        optimizer=None,
    ).fit(X, y)
    m1, s1 = g.predict(Xt, return_std=True)
    m2, s2 = sk.predict(Xt, return_std=True)
    assert np.allclose(m1, m2, atol=1e-6) and np.allclose(s1, s2, atol=1e-6)
