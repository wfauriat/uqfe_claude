"""Steady NS tests: Kovasznay orders, Newton quadratic convergence, non-convergence flag."""

from __future__ import annotations

import numpy as np

from ufe.fem import norms
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.core import Mesh
from ufe.mesh.simple import unit_square
from ufe.ns.steady import solve_steady_ns

RE = 40.0
LAM = RE / 2 - np.sqrt(RE**2 / 4 + 4 * np.pi**2)  # Kovasznay (1948)


def _ex_u(x, y):
    return 1 - np.exp(LAM * x) * np.cos(2 * np.pi * y), LAM / (2 * np.pi) * np.exp(
        LAM * x
    ) * np.sin(2 * np.pi * y)


def _ex_p(x, y):
    return 0.5 * (1 - np.exp(2 * LAM * x))


def _grad(c):
    def g(x, y):
        e = np.exp(LAM * x)
        if c == 0:
            return -LAM * e * np.cos(2 * np.pi * y), 2 * np.pi * e * np.sin(2 * np.pi * y)
        k = LAM / (2 * np.pi)
        return k * LAM * e * np.sin(2 * np.pi * y), k * 2 * np.pi * e * np.cos(2 * np.pi * y)

    return g


def _mesh(n: int) -> Mesh:
    m = unit_square(n)
    pts = m.points * [1.5, 2.0] + [-0.5, -0.5]
    return Mesh(pts, m.triangles, m.boundary_edges, m.boundary_tags, m.tag_names)


def _kovasznay(n: int):
    mesh = _mesh(n)
    V = P2Space(mesh)
    Q = P1Space(V)
    dirichlet = {t: _ex_u for t in mesh.tag_names}
    q = Q.quad(8)
    pmean = float(np.sum(q.wdet * _ex_p(q.x[..., 0], q.x[..., 1])) / np.sum(q.wdet))
    res = solve_steady_ns(V, Q, 1.0 / RE, dirichlet, pressure_mean=pmean)
    N = V.ndofs
    eu = 0.0
    eh = 0.0
    for c in range(2):
        ex = lambda x, y, c=c: _ex_u(x, y)[c]  # noqa: E731
        uc = res.u[c * N : (c + 1) * N]
        eu += norms.l2_error(V, uc, ex) ** 2
        eh += norms.h1_seminorm_error(V, uc, _grad(c)) ** 2
    ep = norms.l2_error(Q, res.p, _ex_p)
    return res, np.sqrt(eu), np.sqrt(eh), ep


def test_kovasznay_orders():
    ns = (8, 16, 32)
    out = [_kovasznay(n) for n in ns]
    assert all(o[0].converged for o in out)
    errs = np.array([[o[1], o[2], o[3]] for o in out])
    orders = np.log2(errs[:-1] / errs[1:])[-1]  # finest pair
    assert abs(orders[0] - 3) < 0.25, orders
    assert abs(orders[1] - 2) < 0.25, orders
    assert abs(orders[2] - 2) < 0.25, orders


def test_newton_quadratic_convergence():
    mesh = _mesh(8)
    V = P2Space(mesh)
    Q = P1Space(V)
    dirichlet = {t: _ex_u for t in mesh.tag_names}
    res = solve_steady_ns(V, Q, 1.0 / RE, dirichlet, switch_tol=1.0, tol=1e-13)
    assert res.converged and res.n_newton >= 4
    h = np.array(res.residuals)
    # observed order p_k = log(r_{k+1}/r_k) / log(r_k/r_{k-1}) on the steps well above round-off
    sel = [i for i in range(2, len(h) - 1) if h[i + 1] > 1e-13]
    p = [np.log(h[i + 1] / h[i]) / np.log(h[i] / h[i - 1]) for i in sel]
    assert len(p) >= 2 and min(p) > 1.6, (h, p)
    assert res.kinds.count("picard") == 0


def test_picard_then_newton_and_nonconvergence_flag():
    mesh = _mesh(4)
    V = P2Space(mesh)
    Q = P1Space(V)
    dirichlet = {t: _ex_u for t in mesh.tag_names}
    ok = solve_steady_ns(V, Q, 1.0 / RE, dirichlet)
    assert ok.converged and ok.n_picard > 0 and ok.n_newton > 0
    assert np.all(np.isfinite(ok.u)) and np.all(np.isfinite(ok.p))
    res = solve_steady_ns(V, Q, 1e-4, dirichlet, max_picard=2, max_newton=1, tol=1e-14)
    assert not res.converged
