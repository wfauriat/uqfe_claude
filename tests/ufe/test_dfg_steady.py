"""DFG 2D-1 steady benchmark: level-0 loose check (fast), finest-level acceptance (slow)."""

from __future__ import annotations

import numpy as np
import pytest

from ufe.dfg.case import CASE_2D1, RunStatus
from ufe.dfg.qoi import ForceEvaluator, coefficients, probe_vertices
from ufe.dfg.steady import _setup, run_steady
from ufe.mesh.dfg import ObstacleGeometry

NABH = {"C_D": 5.57953523384, "C_L": 0.010618948146, "dp": 0.11752016697}
INTERVALS = {
    "C_D": (5.57, 5.59),
    "C_L": (0.0104, 0.0110),
    "L_a": (0.0842, 0.0852),
    "dp": (0.1172, 0.1176),
}


def test_level0_loose():
    res = run_steady(CASE_2D1)
    assert res.status == RunStatus.OK
    s = res.scalars
    assert abs(s["C_D"] - NABH["C_D"]) / NABH["C_D"] < 0.02
    assert abs(s["dp"] - NABH["dp"]) / NABH["dp"] < 0.02
    assert abs(s["C_L"] - NABH["C_L"]) < 0.005
    assert 0.07 < s["L_a"] < 0.10
    assert s["Re"] == pytest.approx(20.0)
    n = _setup(CASE_2D1).V.ndofs
    assert res.fields["u_x"].shape == (n,) and res.fields["u_y"].shape == (n,)
    assert res.fields["p"].shape == (_setup(CASE_2D1).Q.ndofs,)
    assert np.all(np.isfinite(res.fields["u_x"])) and res.info["iterations"] > 0
    # force evaluator and the public coefficient helper agree with the driver
    st = _setup(CASE_2D1)
    u = np.concatenate([res.fields["u_x"], res.fields["u_y"]])
    fd, fl = ForceEvaluator(st.V, st.Q, CASE_2D1.nu).forces(u, res.fields["p"])
    cd, cl = coefficients(fd, fl, CASE_2D1.U_mean)
    assert cd == pytest.approx(s["C_D"]) and cl == pytest.approx(s["C_L"])
    f, r = probe_vertices(st.mesh, ObstacleGeometry())
    assert np.allclose(st.mesh.points[f], [0.15, 0.2]) and np.allclose(
        st.mesh.points[r], [0.25, 0.2]
    )


def test_invalid_geometry_and_nonconvergence():
    bad = run_steady(CASE_2D1.replace(yc=0.05))
    assert bad.status == RunStatus.INVALID_INPUT
    nc = run_steady(CASE_2D1.replace(extra={"max_picard": 1, "max_newton": 1, "tol": 1e-14}))
    assert nc.status == RunStatus.NOT_CONVERGED and not nc.scalars


@pytest.mark.slow
def test_level2_inside_schaefer_turek_intervals():
    res = run_steady(CASE_2D1.replace(level=2))
    assert res.status == RunStatus.OK
    for k, (lo, hi) in INTERVALS.items():
        assert lo <= res.scalars[k] <= hi, (k, res.scalars[k])


def test_cache_distinguishes_inflow_speed():
    """Regression (T09): same geometry, different U_max in one process must not reuse the BCs."""
    from ufe.dfg.case import CASE_2D1
    from ufe.dfg.steady import clear_cache, run_steady

    clear_cache()
    r_low = run_steady(CASE_2D1.replace(U_max=0.2))
    r_ref = run_steady(CASE_2D1)
    clear_cache()
    r_fresh = run_steady(CASE_2D1)
    assert abs(r_ref.scalars["C_D"] - r_fresh.scalars["C_D"]) < 1e-9
    assert abs(r_low.scalars["C_D"] - r_ref.scalars["C_D"]) > 0.1
