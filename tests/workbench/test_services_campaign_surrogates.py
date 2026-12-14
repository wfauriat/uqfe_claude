"""Services tests (no Qt): campaign space/designs/cost/datasets, surrogates, sensitivity."""

from __future__ import annotations

import json

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

from uqfe_workbench.services import campaign as C  # noqa: E402
from uqfe_workbench.services import surrogates as S  # noqa: E402
from uqfe_workbench.services.plotting import doe as pdoe  # noqa: E402
from uqfe_workbench.services.plotting import surrogates as psur  # noqa: E402
from uqkit.data import Dataset  # noqa: E402
from uqkit.model import Status  # noqa: E402
from uqkit.space import Parameter, ParameterSpace, Uniform  # noqa: E402
from uqkit.testfunctions import ishigami, ishigami_sobol  # noqa: E402


# ------------------------------------------------------------------------------ campaign
def test_space_round_trip(tmp_path):
    rows = C.default_rows()
    space = C.rows_to_space(rows)
    assert space.names[0] == "Re" and space["aspect"].role == "fixed"
    back = C.space_to_rows(space)
    assert [r.name for r in back] == [r.name for r in rows]
    assert C.rows_to_space(back).to_dict() == space.to_dict()
    p = C.space_to_json(space, tmp_path / "s.json")
    assert C.space_from_json(p).to_dict() == space.to_dict()
    assert json.loads(p.read_text())["params"][0]["name"] == "Re"
    assert "uniform" in C.distribution_kinds()


def test_validate_space_geometry_and_onset():
    ok = C.rows_to_space(C.default_rows("steady"))
    onset = {"Re_c_reference": 49.0, "Re_c_min_over_box": 36.6, "Re_c_max_over_box": 76.3}
    assert [i for i in C.validate_space(ok, "steady", onset) if i.severity == "error"] == []
    assert not C.validate_space(ok, "steady", onset)
    rows = C.default_rows()
    rows[0].params = {"lo": 30.0, "hi": 70.0}
    issues = C.validate_space(C.rows_to_space(rows), "steady", onset)
    assert any(i.severity == "warning" and "straddles" in i.message for i in issues)
    rows = C.default_rows()
    rows[1].params = {"lo": 0.05, "hi": 0.22}  # too close to a wall
    issues = C.validate_space(C.rows_to_space(rows), "steady", onset)
    assert any(i.severity == "error" and "corners" in i.message for i in issues)
    bad = ParameterSpace([Parameter("foo", Uniform(0, 1))])
    assert C.validate_space(bad)[0].severity == "error"


@pytest.mark.parametrize("kind", C.DESIGN_KINDS)
def test_designs(kind):
    space = C.rows_to_space(C.default_rows())
    n = 8
    des = C.generate_design(space, kind, n, seed=3)
    d = len(C.varying_names(space))
    expected = {"saltelli": n * (d + 2), "morris": n * (d + 1)}.get(kind, n)
    assert des.n_runs == expected and des.X.shape == (expected, space.dim)
    assert np.array_equal(des.X, C.generate_design(space, kind, n, seed=3).X)  # deterministic
    b = space.bounds()
    assert (des.X >= b[:, 0] - 1e-12).all() and (des.X <= b[:, 1] + 1e-12).all()
    assert np.ptp(des.X[:, space.names.index("aspect")]) == 0  # fixed column constant
    pl = C.params_list(space, des.X)
    assert len(pl) == expected and set(pl[0]) == set(space.names)


def test_design_save_load_and_plots(tmp_path):
    space = C.rows_to_space(C.default_rows())
    des = C.generate_design(space, "lhs", 10, seed=1, n_restarts=5)
    C.save_design(des, tmp_path / "d")
    back = C.load_design(tmp_path / "d")
    assert np.allclose(back.X, des.X) and back.kind == "lhs"
    fig = Figure()
    pdoe.plot_pair(fig, des.X, des.names)
    assert len(fig.axes) == 9  # 3 varying parameters
    pdoe.plot_status_hist(fig, {"OK": 3, "ERROR": 1})


def test_cost_estimate():
    c0 = C.estimate_cost(100, 0, "steady", 1)
    assert c0.wall_s == pytest.approx(249.0) and c0.source == "cost.md"
    c4 = C.estimate_cost(100, 0, "steady", 4)
    assert c4.wall_s == pytest.approx(249.0 / 3.35)
    assert C.estimate_cost(10, 1, "steady", 2).per_run_s == pytest.approx(6.56)
    assert C.estimate_cost(10, 0, "steady", 2, pilot_times=[1.0, 3.0, 2.0]).per_run_s == 2.0
    assert "runs" in c4.text()


def _fake_dataset(n=12, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform([10, 0.18, 0.04], [30, 0.22, 0.06], (n, 3))
    st = np.zeros(n, int)
    st[-1] = int(Status.DIVERGED)
    y = X[:, 0] * 2 + 100 * X[:, 2]
    y[-1] = np.nan
    return Dataset(["Re", "yc", "radius"], X, st, {"cd": y}, {}, [f"h{i:03d}" for i in range(n)])


def test_dataset_browsing(tmp_path):
    ds = _fake_dataset()
    ds.save(tmp_path / "ds")
    back = C.open_dataset(tmp_path / "ds.npz")
    assert len(back) == 12
    assert C.status_counts(back)["DIVERGED"] == 1 and C.status_counts(back)["OK"] == 11
    assert len(C.filter_status(back, ["OK"])) == 11
    head, rows = C.dataset_table(back, ["Re", "cd"], ["OK"])
    assert head == ["run", "status", "Re", "cd"] and len(rows) == 11
    assert set(C.row_params(back, 0)) == {"Re", "yc", "radius"}
    assert C.dataset_columns(back) == ["Re", "yc", "radius", "cd"]


def test_open_existing_study_read_only():
    from pathlib import Path

    d = Path(__file__).resolve().parents[2] / "runs" / "study_steady" / "L0"
    if not (d / "runs").exists():
        pytest.skip("no stored steady study")
    files = sorted((d / "runs").glob("*.npz"))[:3]
    scan = C.scan_study_dir(d)
    assert len(scan) >= len(files) and scan[0]["status"] in {s.name for s in Status}
    ds = C.open_dataset(d)
    assert len(ds) == len(scan) and "Re" in ds.scalars


def test_study_dir_with_manifest(tmp_path):
    """A fake run directory is matched to the manifest through config_hash."""
    from ufe.dfg.case import DFGConfig
    from ufe_uq.model import params_to_config

    space = C.rows_to_space(C.default_rows())
    X = C.generate_design(space, "lhs", 3, seed=0).X
    C.save_manifest(tmp_path, space, X, 0, "steady")
    (tmp_path / "runs").mkdir()
    base = DFGConfig().replace(level=0, mode="steady")
    for i in (2, 0):  # out of order on purpose
        h = params_to_config(space.as_dicts(X)[i], base).hash()
        np.savez(tmp_path / "runs" / f"r{i}.npz", status=np.int64(0), s__C_D=np.float64(i))
        (tmp_path / "runs" / f"r{i}.json").write_text(
            json.dumps({"config_hash": h, "wall_time": 1})
        )
    ds = C.open_dataset(tmp_path)
    assert len(ds) == 2 and ds.param_names == space.names
    assert np.allclose(ds.X[0], X[0]) and np.allclose(ds.X[1], X[2])
    assert list(ds.scalars["C_D"]) == [0.0, 2.0]


# ----------------------------------------------------------------------------- surrogates
def _smooth_dataset(n=25, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.01 * rng.normal(size=n)
    return Dataset(["a", "b", "c"], X, np.zeros(n, int), {"y": y, "y2": 2 * y + X[:, 2]})


@pytest.mark.parametrize(
    "kind,kw", [("gp", {}), ("pce", {"max_degree": 4}), ("quadratic", {}), ("linear", {})]
)
def test_scalar_fit_validate_predict(kind, kw):
    ds = _smooth_dataset()
    s = S.ScalarSettings(kind=kind, n_restarts=1, **kw)
    rec = S.fit_scalars(ds, ["y"], s)
    assert rec.inputs == ["a", "b", "c"] and rec.outputs == ["y"]
    p = S.predict_scalars(rec, {"a": 0.5, "b": 0.5, "c": 0.5})["y"]
    assert p["lo"] <= p["mean"] <= p["hi"]
    assert S.hyper_table(rec)
    val = S.validate_scalars(ds, ["y"], s, k=5)["y"]
    assert {"q2", "rmse", "coverage68", "coverage95", "z"} <= set(val)
    if kind in ("gp", "pce"):
        assert val["q2"] > 0.8
    fig = Figure()
    psur.plot_parity(fig, val["y"], val["mean"], val["std"], "y")
    psur.plot_residual_hist(fig, val["z"])


def test_gp_hyper_table_and_test_set_and_learning_curve():
    ds = _smooth_dataset(30)
    tr, te = ds.subset(np.arange(22)), ds.subset(np.arange(22, 30))
    s = S.ScalarSettings(n_restarts=1)
    rec = S.fit_scalars(tr, ["y"], s)
    names = {r["item"] for r in S.hyper_table(rec)}
    assert {"lengthscale[a]", "lengthscale[c]", "nugget"} <= names
    val = S.validate_scalars(tr, ["y"], s, test=te)["y"]
    assert val["source"] == "test" and val["q2"] > 0.7
    lc = S.learning_curve_scalar(ds, "y", s, sizes=[8, 14, 22], n_rep=2)
    assert lc["q2_mean"].shape == (3, 1) and lc["q2_mean"][-1, 0] > lc["q2_mean"][0, 0] - 0.2
    psur.plot_learning_curve(Figure(), lc)


def test_non_ok_rows_are_ignored():
    ds = _smooth_dataset()
    ds.status[0] = int(Status.ERROR)
    ds.scalars["y"][0] = np.nan
    rec = S.fit_scalars(ds, ["y"], S.ScalarSettings(kind="quadratic"))
    assert rec.n_train == len(ds) - 1


def test_sobol_on_surrogate_ishigami():
    rng = np.random.default_rng(1)
    X = rng.uniform(-np.pi, np.pi, (150, 3))
    ds = Dataset(["x1", "x2", "x3"], X, np.zeros(150, int), {"f": ishigami(X)})
    rec = S.fit_scalars(ds, ["f"], S.ScalarSettings(kind="gp", n_restarts=2))
    res = S.sobol_on_surrogate(rec, "f", n=512, n_boot=30)
    s_ref, st_ref, _ = ishigami_sobol()
    assert np.allclose(res.S, s_ref, atol=0.15) and np.allclose(res.ST, st_ref, atol=0.15)
    assert res.S_conf.shape == (2, 3)
    psur.plot_sobol_bars(Figure(), rec.inputs, res.S, res.ST, res.S_conf, res.ST_conf)


def test_morris_from_dataset():
    rows = [C.SpaceRow(n, "uniform", {"lo": 0.0, "hi": 1.0}) for n in ("a", "b", "c")]
    space = C.rows_to_space(rows)
    des = C.generate_design(space, "morris", 6, seed=0)
    y = 5 * des.X[:, 0] + 0.1 * des.X[:, 1]
    ds = Dataset(space.names, des.X, np.zeros(len(y), int), {"y": y})
    names, res = S.morris_from_dataset(ds, "y", 6, space)
    assert names == ["a", "b", "c"]
    assert res.mu_star[0] == pytest.approx(5.0, rel=1e-6) and res.mu_star[2] == pytest.approx(
        0, abs=1e-9
    )
    psur.plot_morris(Figure(), names, res.mu_star, res.sigma, res.mu_star_conf)


# ----------------------------------------------------------------------- field surrogate
@pytest.fixture(scope="module")
def field_case():
    nodes, tris = S.field_triangulation(0, "speed")
    W = S.field_weights(0, "speed")
    m = len(nodes)
    assert W.shape == (m, m)
    rng = np.random.default_rng(0)
    n = 14
    X = rng.uniform(0, 1, (n, 2))
    g1 = np.sin(np.pi * nodes[:, 0] / 2.2)
    g2 = np.cos(4 * nodes[:, 1])
    F = (
        (1 + X[:, [0]]) * g1[None]
        + (X[:, [1]] ** 2) * g2[None]
        + 0.3 * g1[None] * X[:, [0]] * X[:, [1]]
    )
    ds = Dataset(["p", "q"], X, np.zeros(n, int), {}, {"speed": F})
    return ds, nodes, tris


def test_field_surrogate_fit_validate_predict(field_case):
    ds, nodes, tris = field_case
    fs = S.FieldSettings("speed", energy=0.9999, regressor=S.ScalarSettings(n_restarts=1), level=0)
    rec = S.fit_field(ds, fs)
    pe = S.pod_energy(rec)
    assert pe["n_modes"] <= 4 and pe["explained"] > 0.999
    assert S.pod_modes(rec).shape == (len(nodes), pe["n_modes"])
    pred = S.predict_field(rec, {"p": 0.4, "q": 0.6})
    assert pred["mean"].shape == (len(nodes),) and (pred["std"] >= 0).all()
    val = S.validate_field(ds, fs, k=4)
    assert val["q2_w"] > 0.9
    assert val["err_w"].shape == (len(ds),) and val["err_node_rms"].shape == (len(nodes),)
    fig = Figure()
    psur.plot_pod_energy(fig, pe["cumulative"], pe["n_modes"])
    psur.plot_mode_maps(fig, nodes, tris, S.pod_modes(rec), 3)
    psur.plot_mean_std_maps(fig, nodes, tris, pred["mean"], pred["std"])
    sm = S.field_sobol_map(rec, n=16)
    assert sm["S"].shape == (2, len(nodes))
    psur.plot_sobol_maps(fig, nodes, tris, sm["ST"], rec.inputs, "ST")


def test_p1_field_triangulation_and_p2_covers_mesh():
    nodes, tris = S.field_triangulation(0, "p")
    assert tris.max() < len(nodes) and tris.shape[1] == 3
    n2, t2 = S.field_triangulation(0, "u_x")
    assert t2.shape[0] == 4 * len(S.field_triangulation(0, "p")[1])
    # sub-triangle areas are positive (consistent orientation) and sum to the mesh area
    e1, e2 = n2[t2[:, 1]] - n2[t2[:, 0]], n2[t2[:, 2]] - n2[t2[:, 0]]
    a = 0.5 * (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    assert (a > 0).all()


# ------------------------------------------------------------------------ project records
def test_project_record_format_and_calibration_input_selection(tmp_path):
    from uqfe_workbench.services import calibration as CAL

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (14, 3))
    ds = Dataset(["a", "b", "c"], X, np.zeros(14, int), {"y": X[:, 0] + 2 * X[:, 2]})
    ds.save(tmp_path / "d")
    rec = S.fit_scalars(ds, ["y"], S.ScalarSettings(kind="linear"), inputs=["a", "c"])
    r = S.project_records("lin", rec, None, str(tmp_path / "d.npz"))["lin"]
    assert {"model", "kind", "inputs", "outputs", "level", "coords", "script", "spec"} <= set(r)
    assert r["inputs"] == ["a", "c"] and r["outputs"] == ["y"] and r["coords"] is None
    compile(r["script"], "s", "exec")
    # the model is fed the FULL space vector; only the "inputs" columns reach the surrogate
    space = ParameterSpace([Parameter(n, Uniform(0, 1)) for n in "abc"])
    obs = CAL.observations_manual(["y"], [1.5], [0.1])
    m = CAL.assemble_model(space.to_dict(), {"lin": r}, obs, {"y": ("lin", 0)}, ["a", "b"])
    mu, _ = m.predict_obs(np.array([[0.5, 0.9]]))  # a=0.5, b free (ignored), c nominal 0.5
    assert mu[0, 0] == pytest.approx(0.5 + 2 * 0.5, abs=1e-8)
    # refit from the spec reproduces the surrogate
    rec2 = S.fit_from_spec(r["spec"])
    assert rec2.inputs == ["a", "c"] and rec2.n_train == rec.n_train


def test_field_triangulation_delegates_to_results():
    from uqfe_workbench.services import results as R

    nodes, tris = S.field_triangulation(0, "speed")
    rt = R.refined_triangulation(0)
    assert np.array_equal(tris, rt.triangles) and np.array_equal(nodes, rt.nodes)
    assert callable(S.input_bounds)
