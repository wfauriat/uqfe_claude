"""Tests of the unsteady DFG driver: restart identity, divergence, cycle detection utilities."""

from __future__ import annotations

import numpy as np
import pytest

from ufe.dfg import periodic
from ufe.dfg.case import CASE_2D2, RunStatus
from ufe.dfg.checkpoint import checkpoint_path, load_checkpoint, save_checkpoint
from ufe.dfg.unsteady import RunInterrupted, run_unsteady


def _short_cfg(**extra):
    # 15 steps of dt = 0.02 on level 0; checkpoints every 10 steps
    return CASE_2D2.replace(
        level=0, dt=0.02, t_end=0.3, extra={"checkpoint_every": 10, "refactor_every": 5, **extra}
    )


def test_restart_is_bit_identical(tmp_path):
    cfg = _short_cfg()
    ref = run_unsteady(cfg, _keep_state=True)
    assert ref.status == RunStatus.NOT_CONVERGED  # too short for a periodic state
    with pytest.raises(RunInterrupted):
        run_unsteady(cfg, tmp_path, _interrupt_at=12)
    ck = load_checkpoint(tmp_path, cfg.hash())
    assert ck is not None and int(ck["step"]) == 10
    res = run_unsteady(cfg, tmp_path, _keep_state=True)
    assert res.info["resumed"] and res.info["n_steps"] == ref.info["n_steps"] == 15
    for k, v in ref.info["_state"].items():
        assert np.array_equal(v, res.info["_state"][k], equal_nan=True), k
    for k in ("t", "C_D", "C_L", "dp"):
        assert np.array_equal(ref.info["history"][k], res.info["history"][k])


def test_checkpoint_keyed_by_hash_and_atomic(tmp_path):
    a, b = _short_cfg(), _short_cfg().replace(nu=2e-3)
    save_checkpoint(tmp_path, a.hash(), {"x": np.arange(3.0)})
    assert load_checkpoint(tmp_path, b.hash()) is None
    assert np.array_equal(load_checkpoint(tmp_path, a.hash())["x"], np.arange(3.0))
    assert not list(tmp_path.glob("*.tmp*"))
    checkpoint_path(tmp_path, a.hash()).write_bytes(b"garbage")  # corrupted file is ignored
    assert load_checkpoint(tmp_path, a.hash()) is None


def test_blow_up_gives_diverged_with_time():
    cfg = CASE_2D2.replace(level=0, dt=0.5, nu=1e-4, t_end=30.0)
    res = run_unsteady(cfg)
    assert res.status == RunStatus.DIVERGED
    assert 0.0 < res.info["t_fail"] <= 5.0 and res.info["reason"]


def test_invalid_geometry():
    res = run_unsteady(CASE_2D2.replace(level=0, yc=0.02))
    assert res.status == RunStatus.INVALID_INPUT


def test_cycle_detection_synthetic():
    dt = 0.01
    t = np.arange(0.0, 30.0, dt)
    f = 0.3
    cl = (1 - np.exp(-3 * t)) * np.sin(2 * np.pi * f * t)
    cd = 3.2 + 0.01 * np.sin(4 * np.pi * f * t + 0.3)
    dp = 2.5 + 0.1 * np.cos(2 * np.pi * f * t)
    pk = [
        periodic.parabolic_peak(t, cl, i)
        for i in range(1, t.size - 1)
        if cl[i] > cl[i - 1] and cl[i] >= cl[i + 1]
    ]
    pt, py = np.array(pk).T
    assert not periodic.periodic_state(pt[:3], py[:3], 4, 1e-3, 1e-3)[0]
    ok, T = periodic.periodic_state(pt, py, 4, 1e-3, 1e-3)
    assert ok and T == pytest.approx(1 / f, rel=1e-4)
    n_m = int(round(2 * T / dt))
    i0 = 1500
    w = periodic.window_statistics(t, cd, cl, dp, i0, n_m)
    assert w["St"] == pytest.approx(f, rel=1e-4)
    assert w["C_D_max"] == pytest.approx(3.21, abs=1e-6)
    assert w["C_L_max"] == pytest.approx(1 - np.exp(-3 * t[i0]), abs=2e-2)
    assert w["dp_half"] == pytest.approx(2.5, abs=2e-3)  # cos(pi/2 + pi) = 0 at the peaks
    assert not periodic.is_steady(cl, cd, 500, 1e-5)
    assert periodic.is_steady(np.full(2000, 0.3), np.full(2000, 3.0), 500, 1e-5)


@pytest.mark.slow
def test_dfg_2d2_acceptance_finest_level():
    """Schaefer-Turek (1996) intervals on the finest delivered level (level 2), default dt."""
    from ufe.dfg.unsteady import default_dt

    cfg = CASE_2D2.replace(level=2)
    assert default_dt(cfg) <= 1.0 / 200.0
    res = run_unsteady(cfg)
    assert res.status == RunStatus.OK, res.info.get("message")
    s = res.scalars
    assert 3.22 <= s["C_D_max"] <= 3.24
    assert 0.99 <= s["C_L_max"] <= 1.01
    assert 0.295 <= s["St"] <= 0.305
    assert 2.46 <= s["dp_half"] <= 2.50
    assert s["shedding"] == 1.0


@pytest.mark.slow
def test_dfg_2d2_level0_default_run_ok():
    res = run_unsteady(CASE_2D2.replace(level=0))
    assert res.status == RunStatus.OK
    assert 0.29 < res.scalars["St"] < 0.31
    assert set(res.fields) >= {"u_x_mean", "u_y_mean", "p_mean", "u_rms", "p_rms", "v_h1_amp"}


def test_progress_callback():
    calls = []
    res = run_unsteady(_short_cfg(), progress=calls.append, progress_every=5)
    assert res.status == RunStatus.NOT_CONVERGED  # time cap, but the callback ran
    assert [c["step"] for c in calls] == [5, 10, 15]
    assert set(calls[0]) == {"t", "step", "C_D", "C_L"}
    assert calls[-1]["t"] == pytest.approx(0.3)
    assert np.isfinite(calls[-1]["C_D"])
    # default behaviour unchanged: no callback, same result
    res2 = run_unsteady(_short_cfg())
    assert res2.info["history"]["C_D"][-1] == res.info["history"]["C_D"][-1]


# ---- opt-in field snapshots -------------------------------------------------------------------
def test_snapshots_uniform_and_default_off_identical():
    ref = run_unsteady(_short_cfg())
    assert "snapshots" not in ref.info
    res = run_unsteady(_short_cfg(snapshots={"mode": "uniform", "n": 5}))
    for k in ("t", "C_D", "C_L", "dp"):  # the solution itself is unaffected
        assert np.array_equal(ref.info["history"][k], res.info["history"][k])
    sn = res.info["snapshots"]
    n = len(sn["t"])
    assert 2 <= n <= 5 and sn["mode"] == "uniform"
    assert sn["u"].dtype == np.float32 and sn["u"].shape[0] == n == sn["p"].shape[0]
    assert 0 < sn["t"][0] < sn["t"][-1] <= 0.3 + 1e-12 and sn["t"][-1] > 0.2  # spans the run
    assert np.all(np.diff(sn["t"]) > 0)


def test_snapshots_restart_is_bit_identical(tmp_path):
    cfg = _short_cfg(snapshots={"mode": "uniform", "n": 3})  # thinning (stride doubling) kicks in
    ref = run_unsteady(cfg, _keep_state=True)
    with pytest.raises(RunInterrupted):
        run_unsteady(cfg, tmp_path, _interrupt_at=12)
    res = run_unsteady(cfg, tmp_path, _keep_state=True)
    assert res.info["resumed"]
    for k, v in ref.info["_state"].items():
        assert np.array_equal(v, res.info["_state"][k], equal_nan=True), k
    for k in ("t", "u", "p"):
        assert np.array_equal(ref.info["snapshots"][k], res.info["snapshots"][k])
    assert "snap_u" in ref.info["_state"]


def test_snapshots_period_spans_last_period():
    n = 12
    cfg = CASE_2D2.replace(
        level=0, dt=0.01, t_end=12.0,
        extra={"K": 1, "n_cyc": 2, "tol_T": 0.5, "tol_A": 0.9, "amp_min": 0.0, "perturb": 0.2,
               "snapshots": {"mode": "period", "n": n}},
    )  # fmt: skip
    res = run_unsteady(cfg)
    assert res.status == RunStatus.OK
    sn, T = res.info["snapshots"], res.info["period"]
    assert sn["mode"] == "period" and len(sn["t"]) == n
    # one period minus one frame spacing (loose tolerances: detected vs measured period differ)
    assert sn["t"][-1] - sn["t"][0] == pytest.approx(T * (1 - 1 / n), rel=0.15)
    assert sn["t"][-1] <= res.info["t_final"] + 1e-12 and sn["t"][-1] > res.info["t_final"] - T
