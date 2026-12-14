"""Linear-stability tests: hand-made pencil, Stokes eigenvalue on the unit square, DFG onset."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

from ufe.fem.space import P1Space, P2Space
from ufe.mesh.simple import unit_square
from ufe.ns.bc import dfg_dirichlet  # noqa: F401
from ufe.ns.stability import StabilityProblem, generalized_leading, stability_operators
from ufe.ns.steady import SteadyNS


def test_generalized_leading_known_pencil():
    # J = diag(-1..-n) (+ a zero-mass tail), M = diag(1,..,1, 0..0): eigenvalues -1..-n finite
    n, m = 40, 10
    d = -np.arange(1, n + 1, dtype=float)
    J = sp.diags(np.concatenate([d, -np.ones(m)]), format="csc")
    M = sp.diags(np.concatenate([np.ones(n), np.zeros(m)]), format="csc")
    w, v = generalized_leading(J, M, [-1.3 + 0j, -10.3 + 0j], k=4)
    assert abs(w[0] - (-1.0)) < 1e-8
    assert np.allclose(sorted(w.real, reverse=True)[:3], [-1, -2, -3], atol=1e-7)
    # complex pair from a rotation block
    J2 = sp.block_diag([sp.csc_matrix([[0.3, -5.0], [5.0, 0.3]]), sp.diags(d)], format="csc")
    M2 = sp.identity(n + 2, format="csc")
    w2, _ = generalized_leading(J2, M2, [0.31 + 5.1j], k=4)
    assert abs(w2[0].real - 0.3) < 1e-8 and abs(abs(w2[0].imag) - 5.0) < 1e-8


def test_stokes_square_decay():
    """No-slip unit square at rest: all Re(lambda) < 0, leading -nu*52.34 (Stokes eigenvalue)."""
    mesh = unit_square(16)
    V = P2Space(mesh)
    Q = P1Space(V)

    def zero(x, y):
        return np.zeros_like(x), np.zeros_like(x)

    pb = SteadyNS(V, Q, {t: zero for t in mesh.tag_names})
    nu = 0.01
    J, M = stability_operators(pb, nu, None)
    w, _ = generalized_leading(J, M, [-0.5 + 0j, -0.9 + 0j], k=6)
    assert np.all(w.real < 0)
    assert abs(w[0].real / nu + 52.34) < 0.5  # Stokes square: 52.34 (Kuttykuzhin-type benchmark)


@pytest.fixture(scope="module")
def prob():
    return StabilityProblem(0)


def test_dfg_stable_re20_unstable_re100(prob):
    sh = [-3.0 + 2j * np.pi * 0.25 / 0.1]
    stable = prob.analyse(20.0, shifts=sh, k=2)
    assert stable.converged_steady and stable.sigma_max < 0
    unstable = prob.analyse(100.0, shifts=[2.5 + 2j * np.pi * 0.275 / 0.1], k=2)
    assert unstable.sigma_max > 0.5
    assert 0.2 < unstable.St < 0.35
    # conjugate symmetry of the spectrum
    assert np.min(np.abs(unstable.eigenvalues - np.conj(unstable.eigenvalues[0]))) < 1e-6
