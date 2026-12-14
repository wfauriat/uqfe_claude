"""Headless tests of workbench services core: logbus, case, run_case, runners, project (no Qt)."""

from __future__ import annotations

import logging
import subprocess
import sys
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from uqfe_workbench.services import case, logbus, results, runners  # noqa: E402
from uqfe_workbench.services.plotting import fields  # noqa: E402
from uqfe_workbench.services.project import Project, Settings  # noqa: E402

BASE = {"U_max": 0.3, "nu": 1e-3}


# ---- logbus ----------------------------------------------------------------------------------
def test_logbus_ring_buffer_levels_save(tmp_path):
    bus = logbus.LogBus(capacity=5)
    lg = logging.getLogger("uqfe_workbench.test_logbus")
    lg.addHandler(bus)
    lg.setLevel(logging.DEBUG)
    try:
        for i in range(8):
            lg.info("message %d", i)
        lg.warning("careful")
        try:
            raise ValueError("boom")
        except ValueError:
            lg.exception("failed")
    finally:
        lg.removeHandler(bus)
    recs = bus.records()
    assert len(recs) == 5  # bounded
    assert [r["seq"] for r in recs] == sorted(r["seq"] for r in recs)
    assert "ValueError: boom" in recs[-1]["msg"] and recs[-1]["level"] == "ERROR"
    assert [r["level"] for r in bus.records(min_level="WARNING")] == ["WARNING", "ERROR"]
    last = recs[-1]["seq"]
    bus.add_record({"level": "INFO", "name": "w", "msg": "from worker", "pid": 1})
    new = bus.records(since=last)
    assert len(new) == 1 and new[0]["source"] == "worker"
    assert len(bus.records(contains="WORKER")) == 1
    p = bus.save(tmp_path / "sub" / "log.txt")
    assert "from worker" in p.read_text()


# ---- case ------------------------------------------------------------------------------------
def test_param_table_derived_validate_regime():
    names = [p.name for p in case.PARAMS]
    assert names == ["U_max", "Re", "nu", "inflow_asym", "xc", "yc", "radius", "aspect", "angle",
                     "dt", "t_end"]  # fmt: skip
    assert all(p.min <= p.default <= p.max and p.tooltip and p.label for p in case.PARAMS)
    assert "Re" not in case.default_params() and "U_max" not in case.default_params("Re")
    d = case.derived({"U_max": 0.3, "nu": 1e-3})
    assert d["Re"] == pytest.approx(20.0) and d["U_mean"] == pytest.approx(0.2)
    assert case.derived({"Re": 100.0, "nu": 1e-3})["U_max"] == pytest.approx(1.5)
    assert case.validate(case.default_params()) == []
    assert any("both" in e for e in case.validate({"U_max": 0.3, "Re": 20.0}))
    assert any("unknown" in e for e in case.validate({"foo": 1.0}))
    assert any("outside" in e for e in case.validate({"yc": 0.3}))
    corner = {"radius": 0.065, "yc": 0.15, "aspect": 2.0, "xc": 0.15, "angle": 0.78}
    assert case.validate(corner) == []  # the whole documented box is valid
    assert case.validate({"U_max": float("nan")})
    assert case.regime({"Re": 20.0})["label"] == "steady"
    assert case.regime({"Re": 49.0})["label"] == "near onset"
    r = case.regime({"Re": 100.0})
    assert r["label"] == "shedding" and 40 < r["Re_c"] < 60 and "Re_c" in r["text"]


def test_presets_and_preview():
    p = case.preset("DFG 2D-2")
    assert p["mode"] == "unsteady" and p["params"]["U_max"] == 1.5
    p["params"]["U_max"] = 9.0  # a copy
    assert case.PRESETS["DFG 2D-2"]["params"]["U_max"] == 1.5
    cfg = case.DFGConfig(U_max=1.5, mode="unsteady").to_dict()
    assert case.match_preset(cfg) == "DFG 2D-2"
    assert case.match_preset(case.DFGConfig(nu=2e-3).to_dict(), "steady") is None
    t0 = time.perf_counter()
    pv = case.preview_geometry({"U_max": 0.3, "radius": 0.04, "aspect": 1.5, "angle": 0.3}, 0)
    assert time.perf_counter() - t0 < 5
    assert pv.valid and pv.points.shape[1] == 2 and pv.triangles.shape[1] == 3
    assert pv.inflow_u.max() == pytest.approx(0.3, rel=1e-3) and len(pv.outline) > 50
    assert pv.channel == (0.0, 0.0, 2.2, 0.41)
    inv = case.preview_geometry({"yc": 0.05}, 0)
    assert not inv.valid and inv.points is None


# ---- run_case (one level-0 steady run shared by several tests) ----------------------------------
@pytest.fixture(scope="module")
def steady_record():
    return case.run_case(BASE, 0, "steady", {})


def test_run_case_steady_dfg_2d1(steady_record, tmp_path):
    rec = steady_record
    assert rec.ok and rec.mode == "steady" and rec.level == 0 and len(rec.config_hash) == 16
    assert rec.scalars["C_D"] == pytest.approx(5.58, rel=0.02)
    assert rec.config["U_max"] == 0.3 and rec.info["wall_time"] > 0
    assert set(results.field_names(rec)) >= {"speed", "u_x", "u_y", "p", "vorticity"}
    rows = {r["name"]: r for r in results.qoi_table(rec)}
    assert rows["C_D"]["ok"] and rows["L_a"]["ok"] and rows["C_D"]["preset"] == "DFG 2D-1"
    rt, vals = results.field_on_mesh(rec, "speed")
    fig = Figure()
    prev = case.preview_geometry(BASE, 0, with_mesh=False)
    fields.plot_field(fig, rt, vals, obstacle_outline=prev.outline, isolines=True,
                      streamlines=results.streamline_grid(rec, 80, 24))  # fmt: skip
    fig.savefig(tmp_path / "speed.png", dpi=40)
    assert (tmp_path / "speed.png").stat().st_size > 1000
    s, ux = results.line_profile(rec, "u_x", (0.25, 0.2), (0.6, 0.2), 120)
    assert np.nanmin(ux) < 0 < np.nanmax(ux)  # recirculation behind the cylinder
    # persistence round trip
    rec.save(tmp_path, "r1")
    back = case.RunRecord.load(tmp_path, "r1")
    assert back.config_hash == rec.config_hash and back.scalars == rec.scalars
    assert np.array_equal(back.fields["p"], rec.fields["p"]) and back.level == 0


def test_run_case_failure_is_data():
    rec = case.run_case({"radius": 0.2}, 0, "steady")
    assert rec.status == 3 and not rec.ok and rec.status_name == "INVALID_INPUT"
    assert rec.scalars == {} and results.qoi_table(rec) == []


# ---- runners -----------------------------------------------------------------------------------
def test_system_helpers():
    assert 1 <= runners.default_n_runners() <= 8
    assert runners.physical_cores() >= 1
    assert runners.estimate_max_runners(1.0) >= 1
    assert runners.estimate_max_runners(1e12) == 1
    assert runners.memory_warning(10**6, 1000.0) and runners.memory_warning(1, 1.0) is None
    cpu, rss = runners.proc_sample(__import__("os").getpid())
    assert cpu >= 0 and rss > 10
    assert runners.proc_sample(2**22 + 12345) is None


def _wait(pool, job_id, timeout=100.0, until=lambda i: i.status in ("done", "failed", "cancelled")):
    t0, events, worst_poll = time.time(), [], 0.0
    while time.time() - t0 < timeout:
        p0 = time.perf_counter()
        events += pool.poll()
        worst_poll = max(worst_poll, time.perf_counter() - p0)
        info = next(j for j in pool.jobs() if j.job_id == job_id)
        if until(info):
            return info, events, worst_poll
        time.sleep(0.1)
    raise AssertionError(f"timeout waiting for {job_id}: {info}")


@pytest.fixture(scope="module")
def pool():
    p = runners.RunnerPool(2)  # shared: workers stay warm (mesh/import cost is paid once)
    yield p
    p.shutdown()


def test_campaign_cancel_resume_and_set_n_runners(pool, tmp_path):
    assert pool.n_runners == 2
    plist = [dict(BASE, yc=0.19 + 0.01 * i) for i in range(4)]
    dirn = str(tmp_path / "study")
    j1 = pool.submit_campaign(plist, 0, "steady", dirn, name="first")
    info, ev, worst = _wait(pool, j1, until=lambda i: i.n_done >= 1)
    assert info.n_total == 4 and info.kind == "campaign"
    t0 = time.time()
    pool.cancel(j1)
    info, ev2, _ = _wait(pool, j1)
    assert info.status == "cancelled" and time.time() - t0 < 2.0
    n_kept = len(list((tmp_path / "study" / "runs").glob("*.npz")))
    assert 1 <= n_kept < 4  # completed runs kept
    assert not [e for e in ev + ev2 if e.kind == "error"]
    assert worst < 0.1  # poll() never blocks
    ds = pool.result(j1)
    assert len(ds.X) == n_kept and ds.ok_mask.all()

    # resume: cached runs are skipped; reduce the runner count while it runs
    j2 = pool.submit_campaign(plist, 0, "steady", dirn, name="resume")
    assert next(j for j in pool.jobs() if j.job_id == j2).n_done == n_kept
    pool.set_n_runners(1)
    assert pool.n_runners == 1
    info, evs, worst = _wait(pool, j2)
    assert info.status == "done" and info.n_done == 4 and info.progress == 1.0
    assert info.n_failed == 0 and worst < 0.1
    assert {"status", "progress", "result"} <= {e.kind for e in evs}
    ds = pool.result(j2)
    assert len(ds.X) == 4 and ds.ok_mask.all()
    assert np.allclose(ds.X[:, ds.param_names.index("yc")], [p["yc"] for p in plist])
    assert np.all(np.diff(ds.scalars["C_D"]) != 0)
    deadline = time.time() + 5
    while len(pool.workers()) > 1 and time.time() < deadline:
        time.sleep(0.1)
    ws = pool.workers()
    assert len(ws) == 1 and ws[0].rss_mb > 0  # the surplus worker retired, completed runs kept
    # the scheduler logs to the shared log bus
    assert any("campaign" in r["msg"] for r in logbus.get_logbus().records())


def test_single_job_progress_result_and_cancel(pool):
    pool.set_n_runners(2)
    params = {"U_max": 1.5, "nu": 1e-3, "dt": 0.02, "t_end": 0.3}
    jid = pool.submit_single(params, 0, "unsteady", {"progress_every": 5}, name="short")
    info, events, _ = _wait(pool, jid)
    assert info.status == "done" and info.n_done == 1
    rec = pool.result(jid)
    assert rec.status == 2 and rec.mode == "unsteady"  # time cap -> NOT_CONVERGED (data)
    assert info.n_failed == 1
    prog = [e.payload for e in events if e.kind == "progress"]
    assert len(prog) == 3 and set(prog[0]) == {"t", "step", "C_D", "C_L"}
    assert prog[-1]["t"] == pytest.approx(0.3)
    assert len(rec.histories["t"]) == 15 and set(rec.histories) == {"t", "C_D", "C_L", "dp"}
    j2 = pool.submit_single(BASE, 0, "steady")
    _wait(pool, j2, until=lambda i: i.status == "running")
    t0 = time.time()
    pool.cancel(j2)
    info, _, _ = _wait(pool, j2)
    assert info.status == "cancelled" and time.time() - t0 < 2.0
    assert pool.result(j2) is None


# ---- project -----------------------------------------------------------------------------------
def test_project_subscribe_notify_and_round_trip(tmp_path, steady_record):
    from uqkit.surrogates import GaussianProcess

    proj = Project(settings=Settings(n_runners=3, n_threads=1, default_level=1))
    seen: list[str] = []

    def boom(topic):
        raise RuntimeError("subscriber bug")

    proj.subscribe(boom)
    proj.subscribe(seen.append)
    proj.subscribe(seen.append)  # idempotent
    proj.notify("case")
    proj.notify("run")
    assert seen == ["case", "run"]
    proj.unsubscribe(seen.append)

    proj.case = {"params": dict(BASE), "level": 0, "mode": "steady", "extra": {"tol": 1e-9}}
    proj.runs["r1"] = steady_record
    proj.space = {"parameters": [{"name": "yc", "dist": {"type": "uniform", "lo": 0.1, "hi": 0.3}}]}
    X = np.linspace(0, 1, 6).reshape(3, 2)
    proj.designs["d1"] = {"X": X, "names": ["yc", "radius"], "seed": 7, "n": 3}
    proj.datasets["ds"] = str(tmp_path / "ds")
    rng = np.random.default_rng(0)
    Xt = rng.random((12, 2))
    gp = GaussianProcess(n_restarts=1).fit(Xt, Xt[:, 0] + Xt[:, 1] ** 2)
    proj.surrogates["gp one"] = {"model": gp, "inputs": ["yc", "radius"], "seed": 0}
    proj.calibrations["cal"] = {"theta": np.arange(3.0), "seed": 4}
    out = proj.save(tmp_path / "proj")
    assert (out / "project.json").exists() and (out / "runs" / "r1.npz").exists()

    back = Project.load(tmp_path / "proj")
    assert back.settings == proj.settings and back.case == proj.case and back.space == proj.space
    assert np.array_equal(back.designs["d1"]["X"], X) and back.designs["d1"]["seed"] == 7
    assert back.datasets == proj.datasets
    rec = back.runs["r1"]
    assert rec.scalars == steady_record.scalars
    assert np.array_equal(rec.fields["u_x"], steady_record.fields["u_x"])
    assert np.allclose(back.surrogates["gp one"]["model"].predict(Xt), gp.predict(Xt))
    assert np.array_equal(back.calibrations["cal"]["theta"], np.arange(3.0))
    # a pickle with a wrong version tag is refused
    import pickle

    pkl = out / "calibrations" / "cal.pkl"
    d = pickle.loads(pkl.read_bytes())
    d["version"] = 99
    pkl.write_bytes(pickle.dumps(d))
    with pytest.raises(ValueError, match="version"):
        Project.load(out)
    with pytest.raises(ValueError):
        Project().save()
    assert Settings.defaults().n_runners == runners.default_n_runners()


def _run_script(path, cwd):
    return subprocess.run([sys.executable, str(path)], cwd=cwd, capture_output=True, text=True,
                          timeout=100)  # fmt: skip


def test_export_scripts_compile_and_run(tmp_path):
    from uqkit.data import Dataset

    proj = Project(case={"params": dict(BASE), "level": 0, "mode": "steady", "extra": {}})
    proj.designs["tiny"] = {
        "X": np.array([[0.2, 0.05]]), "names": ["yc", "radius"], "seed": 3,
        "directory": str(tmp_path / "study"),
    }  # fmt: skip
    src = proj.export_script("campaign", "tiny")
    compile(src, "campaign.py", "exec")
    assert "CylinderModel" in src and "seed: 3" in src
    p = tmp_path / "campaign.py"
    p.write_text(src)
    r = _run_script(p, tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    ds = Dataset.load(tmp_path / "study" / "dataset")
    assert len(ds.X) == 1 and ds.ok_mask.all() and 5.4 < ds.scalars["C_D"][0] < 5.8
    # the exported script reproduces the pool's runs: same model_id => same cache keys
    assert case.campaign_model_id("steady", 0, {}) in src

    # surrogate script on a tiny synthetic Dataset
    rng = np.random.default_rng(1)
    Xs = rng.random((14, 2))
    from uqkit.model import Status

    Dataset(["a", "b"], Xs, np.full(14, int(Status.OK)),
            {"y": Xs[:, 0] + Xs[:, 1] ** 2}).save(tmp_path / "toy")  # fmt: skip
    proj.surrogates["gp"] = {"dataset": str(tmp_path / "toy"), "output": "y", "seed": 2,
                             "n_restarts": 1}  # fmt: skip
    ssrc = proj.export_script("surrogate", "gp")
    compile(ssrc, "surrogate.py", "exec")
    (tmp_path / "surr.py").write_text(ssrc)
    r = _run_script(tmp_path / "surr.py", tmp_path)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "fitted GP" in r.stdout
    proj.surrogates["custom"] = {"script": "print('hi')\n"}
    assert proj.export_script("surrogate", "custom") == "print('hi')\n"
    proj.calibrations["c"] = {"seed": 5, "engine": "laplace"}
    csrc = proj.export_script("calibration", "c")
    compile(csrc, "cal.py", "exec")
    (tmp_path / "cal.py").write_text(csrc)
    assert _run_script(tmp_path / "cal.py", tmp_path).returncode == 0
    with pytest.raises(ValueError):
        proj.export_script("nope", "x")
    with pytest.raises(KeyError):
        proj.export_script("campaign", "missing")
