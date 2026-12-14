"""Fast smoke test of the unsteady-study pipeline functions on synthetic data (no solver)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import study_unsteady as su  # noqa: E402


def _toy(U: np.ndarray) -> dict[str, np.ndarray]:
    """Smooth stand-ins for (St, C_D_mean, C_L_amp, dp_mean) on the 4-d unit box."""
    re = 80.0 + 60.0 * U[:, 0]
    r = 0.04 + 0.02 * U[:, 2]
    return {
        "St": 0.2 + 0.1 * U[:, 2] - 0.05 * U[:, 0],
        "C_D_mean": 2.5 + 3.0 * (r - 0.04) / 0.02 + 0.002 * (re - 80),
        "C_L_amp": np.sqrt(np.maximum(re - 60.0, 1.0)) * 0.1 * (1 + U[:, 2]),
        "dp_mean": 1e-4 * re**2 * (1 + 0.1 * U[:, 1]),
    }


def test_space_box_in_periodic_regime():
    sp4 = su.make_space()
    X = sp4.from_unit(np.array([[0.0] * 4, [1.0] * 4]))
    assert X[0, 0] == pytest.approx(80.0) and X[1, 0] == pytest.approx(140.0)
    assert sp4.names == su.NAMES


def test_scalar_pipeline_and_sensitivity():
    rng = np.random.default_rng(0)
    Utr, Ute = rng.random((40, 4)), rng.random((30, 4))
    Ytr, Yte = _toy(Utr), _toy(Ute)
    out = su.fit_scalar_models(
        Utr,
        {"St": Ytr["St"], "C_L_amp": Ytr["C_L_amp"]},
        Ute,
        {"St": Yte["St"], "C_L_amp": Yte["C_L_amp"]},
        [20, 40],
        {"GP": lambda: su.GaussianProcess(noise=None, n_restarts=1), "GP-log": su.LogGP},
        cv_folds=4,
    )
    assert out["test"][("GP", "St")]["q2"] > 0.99
    assert out["test"][("GP-log", "C_L_amp")]["q2"] > 0.9
    gp = su.GaussianProcess(noise=None, n_restarts=1).fit(Utr, Ytr["St"])
    r = su.sobol_on_surrogate(gp.predict, 4, n=256, n_boot=20)
    assert r.ST[1] < 0.05 and r.ST[3] < 0.05  # St depends on Re and radius only


def test_field_scores_and_calibration():
    rng = np.random.default_rng(1)
    Utr, Ute = rng.random((40, 4)), rng.random((20, 4))
    x = np.linspace(0, 1, 30)
    mk = lambda U: np.outer(1 + U[:, 0], np.sin(3 * x)) + np.outer(U[:, 1] ** 2, np.cos(2 * x))  # noqa: E731
    sc = su.field_scores(Utr, mk(Utr), Ute, mk(Ute), sp.identity(30).tocsr(), 4)
    assert sc["q2_w"] > 0.99
    names = ["St", "C_D_mean", "C_L_amp", "dp_mean"]
    Y = np.column_stack([_toy(Utr)[s] for s in names])
    gp = su.GaussianProcess(noise=None, n_restarts=1).fit(Utr, Y)
    u_true = np.array([0.6, 0.4, 0.5, 0.5])
    y_true = np.array([_toy(u_true[None])[s][0] for s in names])
    noise = 0.01 * Y.std(axis=0)
    pred = su.ObsPredictor(gp, [0, 1, 2], u_true, [0, 1, 2, 3])
    post = su.build_posterior(pred, y_true, noise, 3)
    eng = su.run_engines(post, 3, n_draws=200, n_burn=200, n_chains=2, n_smc=200)
    assert np.all(np.isfinite(eng["laplace"].mean))
    assert eng["am"].samples.shape == (2, 200, 3) and eng["smc"].particles.shape == (200, 3)
    sm = su.posterior_summary(eng["smc"].particles, su.make_space(), [0, 1, 2])
    assert sm["Re"]["sd"] > 0


def test_bias_and_tables():
    d = su.discretisation_bias(np.array([[1.0, 2.0], [1.2, 2.2], [0.9, 2.1]]), np.zeros((3, 2)))
    assert d["mean"].shape == (2,) and (d["var"] > 0).all()
    assert su.md_table(["a", "b"], [[1, 2]]).count("|") == 9
