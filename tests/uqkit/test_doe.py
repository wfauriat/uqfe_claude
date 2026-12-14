import warnings

import numpy as np
import pytest

from uqkit.doe import (
    latin_hypercube,
    monte_carlo,
    morris_design,
    saltelli_design,
    sobol_sequence,
)
from uqkit.space import Normal, Parameter, ParameterSpace, Uniform


def sp(d=3):
    return ParameterSpace([Parameter(f"x{i}", Uniform(0, 1)) for i in range(d)])


def test_determinism():
    s = ParameterSpace([Parameter("a", Normal(0, 1)), Parameter("b", Uniform(2, 3))])
    for f in (monte_carlo, latin_hypercube):
        assert np.array_equal(f(s, 16, seed=4), f(s, 16, seed=4))
        assert not np.array_equal(f(s, 16, seed=4), f(s, 16, seed=5))
    X, U = monte_carlo(s, 5, return_unit=True)
    assert np.allclose(s.to_unit(X), U)


def test_lhs_stratification():
    n = 50
    X, U = latin_hypercube(sp(4), n, seed=1, return_unit=True)
    for j in range(4):
        assert sorted(np.floor(U[:, j] * n).astype(int)) == list(range(n))
    Xm, Um = latin_hypercube(sp(4), n, seed=1, n_restarts=20, return_unit=True)
    for j in range(4):
        assert sorted(np.floor(Um[:, j] * n).astype(int)) == list(range(n))
    from scipy.spatial.distance import pdist

    assert pdist(Um).min() >= pdist(U).min() - 1e-12


def test_sobol_balance_and_warning():
    U = sobol_sequence(sp(3), 64, seed=0, return_unit=True)[1]
    for j in range(3):
        assert np.sum(U[:, j] < 0.5) == 32
    with pytest.warns(UserWarning):
        sobol_sequence(sp(3), 50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sobol_sequence(sp(3), 32)


def test_saltelli_shapes_and_structure():
    d, n = 3, 16
    des = saltelli_design(sp(d), n, seed=2)
    assert des.A.shape == (n, d) and des.B.shape == (n, d) and des.AB.shape == (d, n, d)
    for i in range(d):
        keep = [j for j in range(d) if j != i]
        assert np.array_equal(des.AB[i][:, keep], des.A[:, keep])
        assert np.array_equal(des.AB[i][:, i], des.B[:, i])
    S = des.stack()
    assert S.shape == (n * (d + 2), d)
    y = np.arange(len(S), dtype=float)
    yA, yB, yAB = des.unstack(y)
    assert yAB.shape == (d, n) and np.array_equal(yA, y[:n])
    assert np.array_equal(yAB[1], y[2 * n + n : 2 * n + 2 * n])
    y2 = np.tile(y[:, None], (1, 2))
    assert des.unstack(y2)[2].shape == (d, n, 2)
    assert np.array_equal(S[2 * n : 3 * n], des.AB[0])


def test_morris_structure():
    d, r, p = 4, 6, 4
    des = morris_design(sp(d), r, levels=p, seed=3)
    assert des.U.shape == (r, d + 1, d) and des.factor.shape == (r, d)
    delta = p / (2 * (p - 1))
    for t in range(r):
        assert sorted(des.factor[t]) == list(range(d))  # each factor once
        for k in range(d):
            diff = des.U[t, k + 1] - des.U[t, k]
            j = des.factor[t, k]
            assert np.isclose(diff[j], des.delta[t, k]) and np.isclose(abs(diff[j]), delta)
            assert np.allclose(np.delete(diff, j), 0)
    assert des.U.min() >= 0 and des.U.max() <= 1
    levels = np.unique(np.round(des.U * (p - 1), 9))
    assert np.allclose(levels, np.round(levels))
    assert des.stack().shape == (r * (d + 1), d)
    assert des.unstack(np.arange(r * (d + 1))).shape == (r, d + 1)


def test_morris_campolongo_spread():
    s = sp(4)
    base = morris_design(s, 5, seed=0, n_candidates=5)
    sel = morris_design(s, 5, seed=0, n_candidates=40)
    from scipy.spatial.distance import cdist

    def spread(des):
        return sum(cdist(des.U[a], des.U[b]).sum() ** 2 for a in range(5) for b in range(a + 1, 5))

    assert sel.U.shape == base.U.shape
    assert spread(sel) > spread(base)
