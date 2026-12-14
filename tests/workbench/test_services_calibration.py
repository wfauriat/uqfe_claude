"""Calibration service on a conjugate linear-Gaussian toy (surrogate = exact linear model)."""

import threading

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest
from matplotlib.figure import Figure

from uqfe_workbench.services import calibration as C
from uqfe_workbench.services.plotting import calibration as P
from uqkit.space import Normal, Parameter, ParameterSpace

D, K, TAU, SIG = 3, 6, 2.0, 0.5
G = np.random.default_rng(42).normal(size=(K, D))
NAMES = [f"p{i}" for i in range(D)]
OBS = [f"y{i}" for i in range(K)]


class Linear:
    def __init__(self, g, var=0.0):
        self.g, self.var = g, var

    def predict(self, X, return_std=False):
        mu = X @ self.g
        return (mu, np.full(len(X), np.sqrt(self.var))) if return_std else mu


def analytic(y, extra=0.0):
    P_ = np.eye(D) / TAU**2 + G.T @ G / (SIG**2 + extra)
    cov = np.linalg.inv(P_)
    return cov @ G.T @ y / (SIG**2 + extra), cov


def make(var=0.0, seed=1, include=True):
    space = ParameterSpace([Parameter(n, Normal(0, TAU)) for n in NAMES])
    th = np.random.default_rng(seed).normal(0, TAU, D)
    truth = lambda p: {o: float(G[i] @ [p[n] for n in NAMES]) for i, o in enumerate(OBS)}  # noqa
    obs = C.synthetic_observations(truth, dict(zip(NAMES, th, strict=True)), OBS, SIG, seed=seed)
    sur = {o: Linear(G[i], var) for i, o in enumerate(OBS)}
    m = C.CalibrationModel(obs, sur, space, list(NAMES), include_surrogate_var=include)
    return m, th


def tol(samples, mean, cov, k=5, ct=0.12):
    flat = samples.reshape(-1, D)
    from uqkit.calibration import mcse_mean

    se = mcse_mean(samples) if samples.ndim == 3 else np.sqrt(np.diag(cov) / 300)
    assert np.all(np.abs(flat.mean(0) - mean) < k * se + 1e-3)
    np.testing.assert_allclose(np.cov(flat.T), cov, rtol=0, atol=ct * np.diag(cov).max())


def test_observations_csv_roundtrip_and_manual(tmp_path):
    o = C.observations_manual(["a", "b"], [1.0, 2.0], [0.1, 0.2])
    C.observations_to_csv(o, tmp_path / "o.csv")
    o2 = C.observations_from_csv(tmp_path / "o.csv")
    assert o2.names == ["a", "b"] and np.allclose(o2.values, [1, 2]) and o2.source == "csv"
    with pytest.raises(ValueError):
        C.observations_manual(["a"], [1.0], [0.0])


def test_synthetic_records_seed_level_and_warns():
    m, _ = make(seed=3)
    assert m.obs.seed == 3 and m.obs.source == "synthetic" and m.obs.theta_true
    fn = lambda p: {"y": 1.0}  # noqa
    with pytest.warns(UserWarning, match="inverse crime"):
        o = C.synthetic_observations(fn, {}, ["y"], 0.1, seed=0, level=0, train_level=0)
    assert o.warnings and o.level == 0
    o = C.synthetic_observations(fn, {}, ["y"], 0.1, seed=0, level=1, train_level=0)
    assert not o.warnings


def test_bias_estimation():
    rng = np.random.default_rng(0)
    coarse = rng.normal(size=(50, 2))
    fine = coarse + np.array([0.3, -0.1]) + 0.05 * rng.standard_normal((50, 2))
    b, v = C.estimate_discretisation_bias(fine, coarse)
    np.testing.assert_allclose(b, [0.3, -0.1], atol=0.03)
    assert np.all(v > 0) and np.all(v < 0.01)


def test_laplace_and_diagnostics_exact():
    m, _ = make()
    mean, cov = analytic(m.obs.values)
    res = C.run_calibration(m, "laplace", {"n_starts": 3})
    np.testing.assert_allclose(res.laplace.mean, mean, atol=1e-4)
    np.testing.assert_allclose(res.laplace.cov, cov, rtol=1e-2, atol=1e-4)
    rows = C.diagnostics_table(res)
    assert [r["name"] for r in rows] == NAMES and not any(r["flag"] for r in rows)


def test_metropolis_recovers_posterior_and_diagnostics():
    m, _ = make()
    mean, cov = analytic(m.obs.values)
    seen = []
    res = C.run_calibration(
        m,
        "metropolis",
        {"n_draws": 3000, "n_burn": 1500, "thin": 2, "seed": 3},
        progress=lambda f, s: seen.append(f),
    )
    tol(res.samples, mean, cov)
    rows = C.diagnostics_table(res, discard=0.1)
    assert all(r["rhat"] < 1.05 and r["ess"] > 400 and not r["flag"] for r in rows)
    assert seen and seen[-1] == 1.0 and max(seen[:-1]) < 1.0


def test_rhat_flag():
    m, _ = make()
    res = C.run_calibration(m, "metropolis", {"n_draws": 200, "n_burn": 50, "seed": 1})
    res.samples = res.samples + np.array([0, 0, 5, 5])[:, None, None]
    assert all(r["flag"] for r in C.diagnostics_table(res))


def test_ensemble_and_smc():
    m, _ = make()
    mean, cov = analytic(m.obs.values)
    r = C.run_calibration(m, "ensemble", {"n_draws": 1500, "n_burn": 500, "thin": 2, "seed": 4})
    assert r.samples.shape == (16, 1500, D)
    tol(r.samples, mean, cov, k=6)
    s = C.run_calibration(m, "smc", {"n_particles": 3000, "seed": 5})
    assert s.samples is None and s.flat.shape == (3000, D)
    assert np.all(np.abs(s.flat.mean(0) - mean) < 5 * np.sqrt(np.diag(cov) / 300))
    np.testing.assert_allclose(np.cov(s.flat.T), cov, atol=0.12 * cov.diagonal().max())
    S = SIG**2 * np.eye(K) + TAU**2 * G @ G.T
    y = m.obs.values
    exact = -0.5 * (y @ np.linalg.solve(S, y) + np.linalg.slogdet(S)[1] + K * np.log(2 * np.pi))
    assert abs(s.log_evidence - exact) < 0.5
    rows = C.diagnostics_table(s)
    assert np.isnan(rows[0]["rhat"])


def test_cancel():
    m, _ = make()
    ev = threading.Event()
    ev.set()
    for eng in ("laplace", "metropolis", "ensemble", "smc"):
        with pytest.raises(C.CalibrationCancelled):
            C.run_calibration(m, eng, cancel=ev)


def test_surrogate_variance_and_bias_options():
    var = 0.8
    m, _ = make(var=var)
    mean, cov = analytic(m.obs.values, var)
    res = C.run_calibration(m, "laplace", {"n_starts": 3})
    np.testing.assert_allclose(res.laplace.cov, cov, rtol=1e-2, atol=1e-4)
    m.include_surrogate_var = False
    _, cov0 = analytic(m.obs.values, 0.0)
    r0 = C.run_calibration(m, "laplace", {"n_starts": 3})
    np.testing.assert_allclose(r0.laplace.cov, cov0, rtol=1e-2, atol=1e-4)
    # bias variance acts like extra variance; bias mean shifts the model
    m.bias_var = np.full(K, var)
    r1 = C.run_calibration(m, "laplace", {"n_starts": 3})
    np.testing.assert_allclose(r1.laplace.cov, cov, rtol=1e-2, atol=1e-4)


def test_fixed_parameters_and_predictive():
    m, th = make()
    m2 = C.CalibrationModel(m.obs, m.surrogates, m.space, NAMES[:2], fixed={NAMES[2]: 0.5})
    assert m2.dim == 2 and m2.full_X(np.zeros((1, 2)))[0, 2] == 0.5
    res = C.run_calibration(m, "laplace", {"n_starts": 3})
    pp = C.posterior_predictive(m, res.flat, n=300)
    assert pp.draws.shape == (300, K)
    assert np.all((pp.lo < pp.mean) & (pp.mean < pp.hi))
    assert np.all(np.abs(pp.mean - m.obs.values) < 4 * SIG)


def test_field_predictive():
    m, _ = make()
    m.field_surrogate = Linear(
        np.stack([G[0], G[1], G[2], G[3]], 1) @ np.eye(4, D).T[:4].T if False else G[0]
    )

    # field surrogate with m=5 nodes: columns scale G[0]
    class F:
        def predict(self, X, return_std=False):
            mu = (X @ G[0])[:, None] * np.arange(1, 6)
            return (mu, np.full_like(mu, 0.1)) if return_std else mu

    m.field_surrogate = F()
    res = C.run_calibration(m, "laplace", {"n_starts": 3})
    mu, sd = C.field_predictive(m, res.flat, n=50)
    assert mu.shape == (5,) and np.all(sd >= 0.1 - 1e-12)
    m.field_surrogate = None
    with pytest.raises(ValueError):
        C.field_predictive(m, res.flat)


def test_coverage_experiment_near_nominal():
    m, _ = make()
    truths = np.random.default_rng(7).normal(0, TAU, (100, D))
    cov = C.coverage_experiment(
        m,
        truths,
        engine="laplace",
        settings={"n_starts": 2, "n_samples": 400},
        levels=(0.5, 0.8, 0.95),
    )
    np.testing.assert_allclose(
        cov.empirical, np.array([0.5, 0.8, 0.95])[:, None] * np.ones(D), atol=0.14
    )
    assert np.all(cov.ci_lo <= cov.empirical) and np.all(cov.empirical <= cov.ci_hi)


def test_plots_render():
    m, th = make()
    res = C.run_calibration(m, "metropolis", {"n_draws": 300, "n_burn": 200, "seed": 2})
    smp = res.samples
    figs = [
        P.trace_plot(smp, NAMES, discard=0.2, truth=th),
        P.corner_plot(res.flat, NAMES, m.prior_pdfs(), th, res.laplace.mean, res.laplace.cov),
    ]
    rows = C.diagnostics_table(res)
    figs.append(P.rhat_ess_plot(NAMES, [r["rhat"] for r in rows], [r["ess"] for r in rows]))
    pp = C.posterior_predictive(m, res.flat, 100)
    figs.append(P.predictive_plot(pp.names, pp.observed, pp.noise_std, pp.mean, pp.lo, pp.hi))
    cv = C.coverage_experiment(m, np.zeros((5, D)), settings={"n_starts": 1, "n_samples": 100})
    figs.append(P.coverage_plot(cv.levels, cv.empirical, cv.ci_lo, cv.ci_hi, NAMES))
    xy = np.random.default_rng(0).random((60, 2))
    figs.append(P.field_map_plot(xy, xy[:, 0], xy[:, 1] * 0.1, "u"))
    for f in figs:
        assert isinstance(f, Figure)
        f.canvas.draw() if f.canvas is not None else None


def test_record():
    m, _ = make()
    res = C.run_calibration(m, "laplace", {"n_starts": 2})
    rec = C.calibration_record("c1", m, res)
    assert rec["engine"] == "laplace" and rec["result"] is res


def test_assemble_from_project_dicts():
    m, _ = make()
    sd = m.space.to_dict()
    rows = C.space_info(sd)
    assert [r["name"] for r in rows] == NAMES and rows[0]["kind"] == "normal"
    recs = {f"s{i}": {"model": Linear(G[i])} for i in range(K)}
    asg = {o: (f"s{i}", None) for i, o in enumerate(OBS)}
    prior = {"kind": "normal", "mu": 1.0, "sigma": 0.5}
    m2 = C.assemble_model(sd, recs, m.obs, asg, NAMES, priors={"p0": prior})
    assert m2.space["p0"].dist.mu == 1.0
    r = C.run_calibration(m2, "laplace", {"n_starts": 2})
    assert r.flat.shape[1] == D
    with pytest.raises(ValueError):
        C.resolve_surrogate({"x": 1})
    obs = C.make_synthetic(
        {"space": sd, "records": recs, "assignment": asg}, {n: 0.1 for n in NAMES}, OBS, 0.1, seed=2
    )
    assert obs.source == "synthetic" and obs.warnings
