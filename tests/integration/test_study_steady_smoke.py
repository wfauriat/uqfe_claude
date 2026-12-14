"""Fast smoke test of the steady-study pipeline functions on synthetic data (no solver)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import study_steady as ss  # noqa: E402


def _toy(U: np.ndarray) -> dict[str, np.ndarray]:
    """Smooth stand-ins: C_D depends on Re only (u0 - u1), dp ~ U^2 f(Re)."""
    logre = U[:, 0] - U[:, 1]
    cd = 5.0 - 2.0 * logre + 0.3 * logre**2 + 0.1 * U[:, 3]
    dp = (0.3 + 0.2 * U[:, 0]) ** 2 * (1.0 + 0.3 * logre)
    return {"C_D": cd, "C_L": 0.4 * (U[:, 2] - 0.5), "dp": dp, "L_a": 0.05 + 0.1 * logre}


def test_space_and_reynolds():
    sp = ss.make_space()
    X = sp.from_unit(np.array([[0.0, 1.0, 0.5, 0.5, 0.5], [1.0, 0.0, 0.5, 0.5, 0.5]]))
    re = ss.reynolds(X)
    assert re[0] == pytest.approx(9.52, abs=0.05)
    assert re[1] == pytest.approx(38.1, abs=0.1)


def test_scalar_pipeline_and_sensitivity():
    rng = np.random.default_rng(0)
    Utr, Ute = rng.random((40, 5)), rng.random((30, 5))
    Ytr, Yte = _toy(Utr), _toy(Ute)
    out = ss.fit_scalar_models(
        Utr,
        {"C_D": Ytr["C_D"], "dp": Ytr["dp"]},
        Ute,
        {"C_D": Yte["C_D"], "dp": Yte["dp"]},
        [20, 40],
        {"GP": lambda: ss.GaussianProcess(noise=None, n_restarts=1), "PCE": ss.UnitPCE},
        cv_folds=4,
    )
    assert out["test"][("GP", "C_D")]["q2"] > 0.99
    assert out["test"][("PCE", "C_D")]["q2"] > 0.99
    gp = ss.GaussianProcess(noise=None, n_restarts=1).fit(Utr, Ytr["C_D"])
    r = ss.sobol_on_surrogate(gp.predict, 5, n=256, n_boot=20)
    # C_D depends on u0, u1 only through Re: S0 ~ S1 and parameters 2, 4 are inert
    assert abs(r.ST[0] - r.ST[1]) < 0.15
    assert r.ST[2] < 0.05 and r.ST[4] < 0.05


def test_field_scores_and_calibration():
    rng = np.random.default_rng(1)
    Utr, Ute = rng.random((40, 5)), rng.random((20, 5))
    x = np.linspace(0, 1, 30)
    mk = lambda U: np.outer(1 + U[:, 0], np.sin(3 * x)) + np.outer(U[:, 1] ** 2, np.cos(2 * x))  # noqa: E731
    sc = ss.field_scores(Utr, mk(Utr), Ute, mk(Ute), sp.identity(30).tocsr(), 4)
    assert sc["q2_w"] > 0.99
    # calibration on the toy observables: 4 parameters, 4 observables
    Y = np.column_stack([_toy(Utr)[s] for s in ("C_D", "dp", "L_a", "C_L")])
    gp = ss.GaussianProcess(noise=None, n_restarts=1).fit(Utr, Y)
    u_true = np.array([0.6, 0.4, 0.5, 0.5, 0.5])
    y_true = np.array([_toy(u_true[None])[s][0] for s in ("C_D", "dp", "L_a", "C_L")])
    noise = 0.01 * Y.std(axis=0)
    pred = ss.ObsPredictor(gp, [0, 1, 2, 3], u_true, [0, 1, 2, 3])
    post = ss.build_posterior(pred, y_true, noise, 4)
    eng = ss.run_engines(post, 4, n_draws=200, n_burn=200, n_chains=2, n_smc=200)
    assert np.all(np.isfinite(eng["laplace"].mean))
    assert eng["am"].samples.shape == (2, 200, 4) and eng["smc"].particles.shape == (200, 4)
    sm = ss.posterior_summary(eng["smc"].particles, ss.make_space(), [0, 1, 3, 2])
    assert "Re" in sm and sm["U_max"]["sd"] > 0
