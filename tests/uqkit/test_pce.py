import numpy as np
import pytest

from uqkit.surrogates.pce import PolynomialChaos, design_matrix, multi_indices
from uqkit.testfunctions import ishigami, ishigami_sobol


@pytest.mark.parametrize("germ", ["legendre", "hermite"])
def test_orthonormality(germ):
    from numpy.polynomial.hermite_e import hermegauss
    from numpy.polynomial.legendre import leggauss

    x, w = hermegauss(30) if germ == "hermite" else leggauss(30)
    w = w / w.sum()
    A = np.arange(6)[:, None]
    Psi = design_matrix(x[:, None], A, [germ])
    assert np.allclose(Psi.T @ (w[:, None] * Psi), np.eye(6), atol=1e-12)


@pytest.mark.parametrize("germ", ["legendre", "hermite"])
def test_exact_on_polynomials(germ):
    rng = np.random.default_rng(1)
    d, p = 3, 3
    A = multi_indices(d, p)
    c = rng.standard_normal(A.shape[0])
    X = rng.uniform(-1, 1, (80, d)) if germ == "legendre" else rng.standard_normal((80, d))
    y = design_matrix(X, A, [germ] * d) @ c
    pce = PolynomialChaos(germ, degree=p).fit(X, y)
    assert np.array_equal(pce.alphas_, A)
    assert np.allclose(pce.coef_[:, 0], c, atol=1e-10)
    assert np.isclose(pce.variance(), (c[1:] ** 2).sum())
    assert np.isclose(pce.mean(), c[0])


def test_ishigami_sobol_and_loo_degree():
    rng = np.random.default_rng(2)
    X = rng.uniform(-np.pi, np.pi, (600, 3))
    pce = PolynomialChaos("legendre", degree=10).fit(X / np.pi, ishigami(X))
    S, ST, var = ishigami_sobol()
    first, total = pce.sobol_indices()
    assert np.allclose(first, S, atol=0.02)
    assert np.allclose(total, ST, atol=0.02)
    auto = PolynomialChaos("legendre", degree="auto", max_degree=12).fit(X / np.pi, ishigami(X))
    assert auto.degree_ >= 8 and auto.loo_error_ < 1e-3


def test_sparse_omp_recovers_sparse_polynomial():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, (60, 4))
    A = multi_indices(4, 5)
    c = np.zeros(A.shape[0])
    for idx in (0, 3, 20, 50):
        c[idx] = rng.standard_normal() + 1.0
    y = design_matrix(X, A, ["legendre"] * 4) @ c
    pce = PolynomialChaos("legendre", degree=5, method="omp").fit(X, y)
    assert np.allclose(pce.coef_[:, 0], c, atol=1e-8)
    Xt = rng.uniform(-1, 1, (50, 4))
    assert np.allclose(pce.predict(Xt), design_matrix(Xt, A, ["legendre"] * 4) @ c, atol=1e-7)


def test_multi_output_and_hyperbolic():
    rng = np.random.default_rng(4)
    X = rng.uniform(-1, 1, (100, 2))
    Y = np.c_[X[:, 0] ** 2, X[:, 0] * X[:, 1]]
    pce = PolynomialChaos("legendre", degree=4, q=0.75).fit(X, Y)
    assert np.allclose(pce.predict(X), Y, atol=1e-9)
    assert pce.sobol_indices().first.shape == (2, 2)
    assert multi_indices(2, 4, 0.75).shape[0] < multi_indices(2, 4).shape[0]
