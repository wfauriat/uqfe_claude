"""Tests of the BDF2 semi-implicit Navier-Stokes stepper (Taylor-Green vortex, solver modes)."""

from __future__ import annotations

import numpy as np
import pytest

from ufe.fem import norms
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.simple import unit_square
from ufe.ns.unsteady import DivergedError, UnsteadyNS, taylor_green

NU = 0.2


def _run_tg(n: int, K: int, T: float = 1.0, solver: str = "gmres", nu: float = NU):
    m = unit_square(n)
    V = P2Space(m)
    Q = P1Space(V)
    ue, pe = taylor_green(nu)
    bc = {tag: (lambda x, y, t: ue(x, y, t)) for tag in m.tag_names}
    ns = UnsteadyNS(V, Q, nu, T / K, bc, time_dependent_bc=True, solver=solver)
    ux, uy = ue(V.nodes[:, 0], V.nodes[:, 1], 0.0)
    s = ns.initial_state(np.concatenate([ux, uy]), pe(Q.nodes[:, 0], Q.nodes[:, 1], 0.0))
    for _ in range(K):
        s = ns.step(s)
    N = V.ndofs
    ex = norms.l2_error(V, s.u[:N], lambda x, y: ue(x, y, T)[0])
    ey = norms.l2_error(V, s.u[N:], lambda x, y: ue(x, y, T)[1])
    ep = norms.l2_error(Q, s.p, lambda x, y: pe(x, y, T))
    return float(np.hypot(ex, ey)), ep, s, ns


def test_taylor_green_temporal_order_two():
    errs = [_run_tg(24, K)[0] for K in (8, 16, 32)]
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(np.abs(orders - 2.0) < 0.3), (errs, orders)


def test_taylor_green_pressure_and_solver_modes_agree():
    e_g, ep_g, s_g, ns_g = _run_tg(12, 8, solver="gmres")
    e_l, ep_l, s_l, _ = _run_tg(12, 8, solver="lu")
    assert ep_g < 5e-2 and e_g < 5e-2
    assert np.max(np.abs(s_g.u - s_l.u)) < 1e-7
    assert ns_g.stats.n_factor < 8  # preconditioner LU reused across steps


def test_divergence_detected_with_time():
    m = unit_square(8)
    V = P2Space(m)
    Q = P1Space(V)
    # inconsistent huge lid data drives |u| above the bound immediately
    bc = {t: (lambda x, y, t_: (100.0 + 0 * x, 0 * x)) for t in m.tag_names}
    ns = UnsteadyNS(V, Q, 1e-3, 0.1, bc, u_bound=10.0)
    s = ns.initial_state(np.zeros(2 * V.ndofs), np.zeros(Q.ndofs))
    with pytest.raises(DivergedError) as ei:
        ns.step(s)
    assert ei.value.t == pytest.approx(0.1)
    assert "bound" in ei.value.reason
