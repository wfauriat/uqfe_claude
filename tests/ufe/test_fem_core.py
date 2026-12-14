"""Quadrature, bases, spaces, assembly identities, boundary integrals, point evaluation."""

import numpy as np
import pytest

from ufe.fem import assembly, basis, norms
from ufe.fem.evaluate import evaluate
from ufe.fem.quadrature import triangle_rule
from ufe.fem.space import P1Space, P2Space
from ufe.mesh import annulus, disk, unit_square


def _exact_mono(a, b):
    from math import factorial

    return factorial(a) * factorial(b) / factorial(a + b + 2)


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6, 8, 10])
def test_triangle_rule_exactness(degree):
    pts, w = triangle_rule(degree)
    for a in range(degree + 1):
        for b in range(degree + 1 - a):
            assert np.sum(w * pts[:, 0] ** a * pts[:, 1] ** b) == pytest.approx(
                _exact_mono(a, b), rel=1e-12
            )


def test_basis_partition_and_nodality():
    pts = np.array([[0.2, 0.3], [0.5, 0.1]])
    assert np.allclose(basis.p2_values(pts).sum(1), 1.0)
    assert np.allclose(basis.p2_ref_grads(pts).sum(1), 0.0)
    nodes = np.array([[0, 0], [1, 0], [0, 1], [0.5, 0.5], [0, 0.5], [0.5, 0]], float)
    assert np.allclose(basis.p2_values(nodes), np.eye(6))


def test_spaces_and_meshes():
    for m in (unit_square(3), disk(3), annulus(3)):
        m.validate()
    m = unit_square(4)
    V = P2Space(m)
    assert V.ndofs == m.n_vertices + V.n_edges
    assert np.allclose(V.nodes[: m.n_vertices], m.points)
    # Euler: nv - ne + nt = 1 (simply connected)
    assert m.n_vertices - V.n_edges + m.n_triangles == 1
    assert V.boundary_dofs("bottom").size == 2 * 4 + 1
    assert np.allclose(V.nodes[V.boundary_dofs("left"), 0], 0.0)


def test_curved_midpoints_on_circle_and_area():
    m = disk(6)
    Vc, Vs = P2Space(m), P2Space(m, curved=False)
    bd = Vc.boundary_dofs("circle")
    assert np.allclose(np.hypot(*Vc.nodes[bd].T), 1.0)
    assert np.hypot(*Vs.nodes[bd].T).min() < 0.999
    err_c = abs(assembly.mass(Vc).sum() - np.pi)
    err_s = abs(assembly.mass(Vs).sum() - np.pi)
    assert err_c < 1e-4 < err_s
    # (P1,P1) mass on the same geometry integrates the same area
    assert assembly.mass(P1Space(Vc)).sum() == pytest.approx(assembly.mass(Vc).sum(), rel=1e-12)
    # mixed mass has consistent sums
    assert assembly.mass(P1Space(Vc), Vc).sum() == pytest.approx(assembly.mass(Vc).sum())


def test_mass_stiffness_basic():
    V = P2Space(unit_square(5))
    M, K = assembly.mass(V), assembly.stiffness(V)
    one = np.ones(V.ndofs)
    assert one @ M @ one == pytest.approx(1.0)
    assert np.abs(K @ one).max() < 1e-12
    x = V.nodes[:, 0]
    assert x @ K @ x == pytest.approx(1.0)  # int |grad x|^2
    assert abs(K - K.T).max() < 1e-13
    f = assembly.load(V, lambda x, y: x * y)
    assert f.sum() == pytest.approx(0.25)


def test_divergence_properties():
    m = unit_square(6)
    V = P2Space(m)
    Q = P1Space(V)
    B = assembly.divergence(V, Q)
    N = V.ndofs
    # constant velocity is divergence-free
    for c in ([1.0, 0.0], [0.3, -0.7]):
        assert np.abs(B @ np.concatenate([np.full(N, c[0]), np.full(N, c[1])])).max() < 1e-13
    # B u = -int q div u; u = (x, y) has div 2 -> sum_i (B u)_i = -2 |Omega|
    u = np.concatenate([V.nodes[:, 0], V.nodes[:, 1]])
    assert (B @ u).sum() == pytest.approx(-2.0)
    # constant pressure: B^T 1 vanishes on dofs not on the boundary (= -int div phi_j)
    g = B.T @ np.ones(Q.ndofs)
    interior = np.setdiff1d(np.arange(N), V.boundary_dofs(list(m.tag_names)))
    assert np.abs(g[interior]).max() < 1e-13 and np.abs(g[N + interior]).max() < 1e-13


def test_convection_matches_continuous_and_is_skew():
    errs = []
    for n in (8, 16):
        V = P2Space(unit_square(n))
        x, y = V.nodes.T
        s2 = np.sin(np.pi * x) ** 2
        w = np.concatenate(
            [
                np.pi * s2 * np.sin(2 * np.pi * y),
                -np.pi * np.sin(2 * np.pi * x) * np.sin(np.pi * y) ** 2,
            ]
        )
        C = assembly.convection(V, w)
        u = np.cos(x) * y
        # int (w.grad u) u over the domain compared against its skew-symmetry: u^T C u ~ 0
        errs.append(abs(u @ C @ u))
        Cs = C + C.T
        assert abs(Cs).max() < 1e-1
    assert errs[1] < errs[0] / 4
    # exact check of C(w) on u = x: C(w) u = int w_x phi_i
    V = P2Space(unit_square(6))
    w = np.concatenate([np.ones(V.ndofs) * 2.0, np.ones(V.ndofs) * 3.0])
    ux = V.nodes[:, 0]
    assert np.allclose(
        assembly.convection(V, w) @ ux, 2.0 * assembly.load(V, lambda x, y: 1 + 0 * x)
    )


def test_newton_term_is_derivative_of_convection():
    V = P2Space(unit_square(5))
    rng = np.random.default_rng(1)
    w, d, u = (rng.standard_normal(2 * V.ndofs) for _ in range(3))
    ca = assembly.ConvectionAssembler(V)

    def conv(w_, u_):  # (w . grad) u, both vector fields
        c = ca.convection(w_)
        N = V.ndofs
        return np.concatenate([c @ u_[:N], c @ u_[N:]])

    lhs = conv(w + d, u) - conv(w, u)  # = int (d . grad u) v
    N_u = ca.newton(u) @ d  # int (d . grad u) v via N(u) d
    assert np.allclose(lhs, N_u)


def test_convection_assembly_reuse_consistency():
    V = P2Space(unit_square(7))
    w = np.random.default_rng(2).standard_normal(2 * V.ndofs)
    ca = assembly.ConvectionAssembler(V)
    assert abs(ca.convection(w) - ca.convection(w)).max() == 0
    assert abs(ca.convection(w) - assembly.convection(V, w)).max() == 0


def test_boundary_integrals():
    m = disk(6)
    V = P2Space(m)
    bm = assembly.assemble_boundary_mass(V, "circle")
    one = np.ones(V.ndofs)
    assert one @ bm @ one == pytest.approx(2 * np.pi, abs=1e-5)  # perimeter
    # int x n_x ds over the circle = area
    bq = assembly.boundary_quadrature(V, "circle")
    assert np.sum(bq.wds * bq.x[..., 0] * bq.normal[..., 0]) == pytest.approx(np.pi, abs=1e-5)
    f = assembly.assemble_boundary_load(V, "circle", lambda x, y: x**2)
    assert f.sum() == pytest.approx(np.pi, abs=1e-5)
    Q = P1Space(V)
    assert (assembly.assemble_boundary_mass(Q, "circle")).sum() == pytest.approx(
        2 * np.pi, abs=1e-5
    )
    sq = P2Space(unit_square(4))
    assert assembly.assemble_boundary_mass(sq, ["bottom", "top"]).sum() == pytest.approx(2.0)
    bq = assembly.boundary_quadrature(sq, "right")
    assert np.allclose(bq.normal, [1.0, 0.0])


def test_dirichlet_elimination():
    V = P2Space(unit_square(4))
    K = assembly.stiffness(V) + assembly.mass(V)
    xe = V.nodes[:, 0] + 2 * V.nodes[:, 1]
    rhs = K @ xe
    bd = V.boundary_dofs(["left", "bottom"])
    s = assembly.apply_dirichlet(K, rhs, bd, xe[bd])
    import scipy.sparse.linalg as spla

    assert np.allclose(s.expand(spla.spsolve(s.K, s.rhs)), xe)


def test_evaluate_points():
    m = unit_square(8)
    V = P2Space(m)
    f = lambda x, y: x**2 + x * y - 3 * y**2  # noqa: E731
    u = V.interpolate(f)
    pts = np.array([[0.31, 0.62], [0.9, 0.05], [0.5, 0.5], [1.5, 0.5]])
    val, g = evaluate(V, u, pts, grad=True)
    assert np.allclose(val[:3], f(pts[:3, 0], pts[:3, 1]))
    assert np.allclose(g[:3, 0], 2 * pts[:3, 0] + pts[:3, 1])
    assert np.allclose(g[:3, 1], pts[:3, 0] - 6 * pts[:3, 1])
    assert np.isnan(val[3])
    Q = P1Space(V)
    p = Q.interpolate(lambda x, y: 2 * x - y)
    v1, g1 = evaluate(Q, p, pts[:3], grad=True)
    assert np.allclose(v1, 2 * pts[:3, 0] - pts[:3, 1]) and np.allclose(g1, [2, -1])
    # curved elements: quadratic reproduced on the disk interior
    Vd = P2Space(disk(5))
    ud = Vd.interpolate(f)
    pd = np.array([[0.1, 0.2], [-0.4, 0.3]])
    assert np.allclose(evaluate(Vd, ud, pd), f(pd[:, 0], pd[:, 1]))


def test_norms_exact_interpolant():
    V = P2Space(unit_square(4))
    f = lambda x, y: x**2 - y  # noqa: E731
    u = V.interpolate(f)
    assert norms.l2_error(V, u, f) < 1e-14
    assert norms.h1_seminorm_error(V, u, lambda x, y: np.stack([2 * x, -1 + 0 * x], -1)) < 1e-13
