"""Observed convergence orders (SPEC section 5) on 3-4 refinement levels, tolerance +-0.2."""

import numpy as np
import pytest

from ufe.fem import assembly
from ufe.fem import verification as v
from ufe.mesh import unit_square
from ufe.ns.stokes import solve_stokes


def _last_order(rows, key):
    return v.observed_orders([r["h"] for r in rows], [r[key] for r in rows])[-1]


def test_poisson_p1_orders():
    rows = v.poisson_square(levels=(4, 8, 16, 32), degree=1)
    assert _last_order(rows, "l2") == pytest.approx(2.0, abs=0.2)
    assert _last_order(rows, "h1") == pytest.approx(1.0, abs=0.2)


def test_poisson_p2_orders():
    rows = v.poisson_square(levels=(4, 8, 16, 32), degree=2)
    assert _last_order(rows, "l2") == pytest.approx(3.0, abs=0.2)
    assert _last_order(rows, "h1") == pytest.approx(2.0, abs=0.2)


def test_stokes_taylor_hood_orders():
    rows = v.stokes_square(levels=(4, 8, 16, 32))
    assert _last_order(rows, "u_l2") == pytest.approx(3.0, abs=0.2)
    assert _last_order(rows, "u_h1") == pytest.approx(2.0, abs=0.2)
    assert _last_order(rows, "p_l2") == pytest.approx(2.0, abs=0.2)


def test_curved_boundary_restores_order():
    straight = v.poisson_disk(levels=(2, 4, 8, 16), curved=False)
    curved = v.poisson_disk(levels=(2, 4, 8, 16), curved=True)
    assert _last_order(straight, "l2") == pytest.approx(2.0, abs=0.2)
    assert _last_order(curved, "l2") == pytest.approx(3.0, abs=0.2)
    assert curved[-1]["l2"] < straight[-1]["l2"] / 20


def test_disk_area_rates():
    c = v.disk_area(levels=(2, 4, 8), curved=True)
    s = v.disk_area(levels=(2, 4, 8), curved=False)
    assert _last_order(c, "err") == pytest.approx(4.0, abs=0.3)
    assert _last_order(s, "err") == pytest.approx(2.0, abs=0.2)


def test_stokes_do_nothing_outflow_poiseuille():
    """Exact P2/P1 Poiseuille flow; natural BC on 'right' fixes p = 0 there (p = 2 nu (1-x))."""
    nu = 0.5
    m = unit_square(6)

    def prof(x, y):
        return y * (1 - y) + 0 * x, 0 * x

    sol = solve_stokes(
        m, nu, {"bottom": prof, "top": prof, "left": prof}, f=lambda x, y: (0 * x, 0 * x)
    )
    ux, _ = prof(sol.V.nodes[:, 0], sol.V.nodes[:, 1])
    assert np.abs(sol.ux - ux).max() < 1e-10 and np.abs(sol.uy).max() < 1e-10
    assert np.abs(sol.p - 2 * nu * (1 - m.points[:, 0])).max() < 1e-9
    # do-nothing traction check: int (nu du/dn - p n) . e_x over the outflow ~ 0
    f = assembly.assemble_boundary_load(sol.Q, "right", lambda x, y: 1.0 + 0 * x)
    assert f @ sol.p == pytest.approx(0.0, abs=1e-10)
