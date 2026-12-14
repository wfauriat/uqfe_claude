"""End-to-end UQ study of the DFG cylinder in the steady regime (gate G3).

Single entry point; every stage is cached on disk and resumable:

* solver runs: ``uqkit.study.Study`` directories under ``runs/study_steady/{L0,L1,L2,U0}``
  (git-ignored);
* stage results (pickles): ``runs/study_steady/stages/<name>.pkl`` (delete a file or pass
  ``--force <name>`` to recompute);
* committed artefacts: figures in ``docs/figures/steady/``, small tables / JSON in
  ``docs/results/steady/``.

Usage::

    uv run python scripts/study_steady.py [--stage all|data|surrogates|sensitivity|dimensional|
                                           calibration|coverage|tables] [--workers 8] [--force NAME]

Stages: ``data`` (all solver campaigns), ``surrogates`` (scalar + field surrogates, learning curves,
CV / test scores), ``sensitivity`` (Sobol on surrogate and solver, Morris, Sobol maps),
``dimensional`` (Re-collapse check), ``calibration`` (synthetic-data inverse problem),
``coverage`` (repeated synthetic truths), ``tables`` (markdown tables from the stage results).

The pipeline functions below (``fit_scalar_models``, ``scalar_scores``, ``sobol_on_surrogate``,
``build_posterior``, ``posterior_summary`` ...) are solver independent so that the smoke test
can run them on synthetic data.

Parameter box (steady regime, Re = (2/3) U_max D / nu with D = 0.1):
U_max ~ LogUniform(0.2, 0.4), nu ~ LogUniform(0.7e-3, 1.4e-3) (equal log width ln 2, so the
Sobol indices of U_max and nu are exactly equal for outputs depending on Re only), giving
Re in [9.5, 38]; inflow_asym ~ U(-0.2, 0.2); radius ~ U(0.04, 0.06); yc ~ U(0.18, 0.22).
References: Schaefer & Turek (1996) (DFG benchmark); Saltelli et al. (2010), Jansen (1999), Morris
(1991), Sudret (2008), Rasmussen & Williams (2006), Kennedy & O'Hagan (2001) (model discrepancy).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# limit BLAS threads (the solver pool uses 8 processes; surrogates use a few threads)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "study_steady"
FIG = ROOT / "docs" / "figures" / "steady"
RES = ROOT / "docs" / "results" / "steady"

from uqkit import doe  # noqa: E402
from uqkit.calibration import (  # noqa: E402
    GaussianLikelihood,
    LogPosterior,
    adaptive_metropolis,
    effective_sample_size,
    empirical_coverage,
    ensemble_sampler,
    laplace_approximation,
    smc_sampler,
    split_rhat,
    uniform_prior,
)
from uqkit.reduction import WeightedPOD  # noqa: E402
from uqkit.sensitivity import morris_indices, sobol_from_saltelli  # noqa: E402
from uqkit.space import LogUniform, Parameter, ParameterSpace, Uniform  # noqa: E402
from uqkit.surrogates import (  # noqa: E402
    FieldSurrogate,
    GaussianProcess,
    LinearRegression,
    MeanPredictor,
    PolynomialChaos,
    coverage,
    cross_validate,
    q2,
    rmse,
)

NAMES = ["U_max", "nu", "inflow_asym", "radius", "yc"]
SCALARS = ["C_D", "C_L", "dp", "L_a"]
FIELDS = ["u_x", "u_y", "p", "vorticity"]
N_PROD = 256  # production training size (justified by the learning curves)
N_TRAIN_MAX = 512
N_TEST = 256
LC_SIZES = [16, 32, 64, 128, 256, 512]
CAL_NAMES = ["U_max", "nu", "radius", "inflow_asym"]  # calibrated parameters (yc fixed 0.2)
TRUTH = {"U_max": 0.30, "nu": 1.0e-3, "radius": 0.0525, "inflow_asym": 0.08, "yc": 0.20}
NOISE_FRAC = 0.02  # observation noise sd = NOISE_FRAC * (prior sd of the observable), main case
NOISE_ABLATION = (0.02, 0.005, 0.002, 0.0005)  # bias / surrogate-variance ablation, main truth
NOISE_COVERAGE = (0.02, 0.005, 0.0005)  # noise levels of the repeated-truth coverage study


# ---------------------------------------------------------------------------------------------
# problem definition
# ---------------------------------------------------------------------------------------------
def make_space() -> ParameterSpace:
    return ParameterSpace(
        [
            Parameter("U_max", LogUniform(0.2, 0.4), unit="m/s", description="peak inflow"),
            Parameter("nu", LogUniform(0.7e-3, 1.4e-3), unit="m2/s", description="viscosity"),
            Parameter("inflow_asym", Uniform(-0.2, 0.2), description="inflow asymmetry"),
            Parameter("radius", Uniform(0.04, 0.06), unit="m", description="cylinder radius"),
            Parameter("yc", Uniform(0.18, 0.22), unit="m", description="cylinder centre height"),
        ]
    )


def reynolds(X: np.ndarray) -> np.ndarray:
    """Re = (2/3) U_max D / nu with D = 0.1 (columns U_max, nu first)."""
    return (2.0 / 3.0) * X[:, 0] * 0.1 / X[:, 1]


def log(msg: str) -> None:
    print(f"[study_steady {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def cached(name: str, fn, force: set[str]):
    path = RUNS / "stages" / f"{name}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and name not in force and "all" not in force:
        with open(path, "rb") as f:
            return pickle.load(f)
    t0 = time.perf_counter()
    out = fn()
    log(f"stage {name}: {time.perf_counter() - t0:.1f} s")
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


def save_json(name: str, obj: Any) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1, default=_json_default))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


# ---------------------------------------------------------------------------------------------
# solver campaigns (stage "data")
# ---------------------------------------------------------------------------------------------
try:  # solver-side imports are only needed for the solver campaigns (not for synthetic tests)
    from ufe_uq import CylinderModel
except Exception:  # pragma: no cover
    CylinderModel = object  # type: ignore[assignment,misc]


@dataclass
class SafeCylinder(CylinderModel):  # type: ignore[misc,valid-type]
    """CylinderModel that clears the ufe steady-solver setup cache before every run.

    WORKAROUND for a solver bug: ``ufe.dfg.steady._setup`` caches the SteadyNS problem (incl. the
    Dirichlet data, hence U_max) under a key (level, xc, yc, a, b, angle, inflow_asym) that omits
    U_max. Two runs in the same process with identical geometry/asymmetry but different U_max
    silently return results for the first U_max (status OK). Random-geometry designs never hit the
    cache; Saltelli / Morris / one-at-a-time designs do.
    """

    def __call__(self, params: dict[str, float]):
        from ufe.dfg.steady import clear_cache

        clear_cache()
        return super().__call__(params)


def run_level(level: int, space: ParameterSpace, X: np.ndarray, workers: int, tag: str = ""):
    from uqkit.study import Study

    model = SafeCylinder(level=level, mode="steady")
    st = Study(model, space, RUNS / f"L{level}", model_id=f"cyl-steady-L{level}{tag}")
    return st.run(X, n_workers=workers, progress=False)


def dimensional_design(space: ParameterSpace, n_base: int = 8, seed: int = 11) -> np.ndarray:
    """n_base base points, each repeated with 2 other (U_max, nu) pairs of equal Re.

    Rows [3 i, 3 i + 1, 3 i + 2] share Re, inflow_asym, radius, yc. U_max is rescaled by 0.6 and
    1.4 (the viscosity follows to keep Re), i.e. these pairs lie partly outside the study box,
    which is fine for the solver."""
    base = space.sample(n_base, rng=seed)
    rows = []
    for x in base:
        for f in (1.0, 0.6, 1.4):
            r = x.copy()
            r[0], r[1] = x[0] * f, x[1] * f
            rows.append(r)
    return np.array(rows)


def shed_check(space: ParameterSpace, X: np.ndarray, workers: int):
    """Unsteady runs (perturbed start) for the highest-Re samples: does anything shed?"""
    from ufe.dfg.case import DFGConfig
    from uqkit.study import Study

    extra = {"perturb": 0.05, "t_max": 50.0, "steady_eps": 1e-3, "steady_window": 5.0}
    model = CylinderModel(
        level=0, mode="unsteady", base=DFGConfig(extra=extra), fields=("u_x_mean",)
    )
    st = Study(model, space, RUNS / "U0", model_id="cyl-unsteady-shedcheck")
    return st.run(X, n_workers=workers, progress=False)


def _audit(safe, unsafe) -> dict[str, int]:
    """Number of rows where the first (cache-contaminated) campaign differs from the safe one."""
    a, b = safe.scalars["C_D"], unsafe.scalars["C_D"]
    bad = np.abs(a - b) > 1e-6 * np.abs(a)
    return {"rows": len(a), "corrupted": int(np.nansum(bad))}


def stage_data(workers: int) -> dict[str, Any]:
    space = make_space()
    d: dict[str, Any] = {}
    t0 = time.perf_counter()
    X_train = doe.sobol_sequence(space, N_TRAIN_MAX, seed=1)
    X_test = doe.latin_hypercube(space, N_TEST, seed=2)
    log("level-0 training set (Sobol, nested) and test set (LHS)")
    d["train"] = run_level(0, space, X_train, workers)
    d["test"] = run_level(0, space, X_test, workers)
    log(f"  train/test done {time.perf_counter() - t0:.0f} s")
    # solver-based Sobol (Saltelli n = 64) and Morris
    sal = doe.saltelli_design(space, 64, seed=3)
    d["saltelli_X"] = sal.stack()
    d["saltelli"] = run_level(0, space, sal.stack(), workers, tag="-safe")
    d["saltelli_unsafe"] = run_level(0, space, sal.stack(), workers)  # cached 1st campaign
    mor = doe.morris_design(space, r=20, levels=4, seed=4, n_candidates=60)
    d["morris_U"] = mor.U
    d["morris"] = run_level(0, space, mor.stack(), workers, tag="-safe")
    d["morris_unsafe"] = run_level(0, space, mor.stack(), workers)
    log(f"  saltelli/morris done {time.perf_counter() - t0:.0f} s")
    # dimensional analysis pairs
    Xd = dimensional_design(space)
    d["dim_X"] = Xd
    d["dim"] = run_level(0, space, Xd, workers, tag="-safe")
    d["dim_unsafe"] = run_level(0, space, Xd, workers)
    d["bug_audit"] = {k: _audit(d[k], d[k + "_unsafe"]) for k in ("saltelli", "morris", "dim")}
    log(f"cache-bug audit (rows whose C_D changed with the safe wrapper): {d['bug_audit']}")
    # paired level-0 / level-1 and level-0 / level-2 runs for the discretisation-bias estimate
    X_p1 = doe.sobol_sequence(space, 32, seed=5)
    X_p2 = doe.sobol_sequence(space, 16, seed=6)
    d["pair1_X"], d["pair2_X"] = X_p1, X_p2
    d["pair1_l0"], d["pair2_l0"] = (
        run_level(0, space, X_p1, workers),
        run_level(0, space, X_p2, workers),
    )
    d["pair1_l1"] = run_level(1, space, X_p1, workers)
    log(f"  level-1 pairs done {time.perf_counter() - t0:.0f} s")
    # level-1 truths for the coverage study (24, fresh LHS) and level-2 pairs + main truth
    X_cov = doe.latin_hypercube(space, 24, seed=7)
    d["cov_X"] = X_cov
    d["cov_l1"] = run_level(1, space, X_cov, workers)
    d["pair2_l2"] = run_level(2, space, X_p2, workers)
    x_truth = np.array([[TRUTH[n] for n in NAMES]])
    d["truth_X"] = x_truth
    d["truth_l2"] = run_level(2, space, x_truth, workers)
    d["truth_l0"] = run_level(0, space, x_truth, workers)
    log(f"  level-2 done {time.perf_counter() - t0:.0f} s")
    # shedding check on the two highest-Re samples of the whole box
    allX = np.vstack([X_train, X_test])
    top = allX[np.argsort(-reynolds(allX))[:2]]
    d["shed_X"] = top
    try:
        d["shed"] = shed_check(space, top, min(workers, 2))
    except Exception as exc:  # the check is informative only
        d["shed"] = None
        log(f"shed check failed: {exc!r}")
    d["time"] = time.perf_counter() - t0
    return d


# ---------------------------------------------------------------------------------------------
# surrogates (solver independent)
# ---------------------------------------------------------------------------------------------
class UnitPCE:
    """PCE on unit-hypercube coordinates u in [0, 1]^d (Legendre germ 2u - 1)."""

    def __init__(self, **kw: Any) -> None:
        self.pce = PolynomialChaos(germs="legendre", degree="auto", max_degree=10, **kw)

    def fit(self, X, y):
        self.pce.fit(2.0 * np.asarray(X) - 1.0, y)
        return self

    def predict(self, X, return_std: bool = False):
        return self.pce.predict(2.0 * np.asarray(X) - 1.0, return_std=return_std)

    @property
    def degree_(self) -> int:
        return self.pce.degree_


def make_factories(n_restarts: int = 3) -> dict[str, Any]:
    return {
        "GP": lambda: GaussianProcess(
            kernel="matern52", ard=True, noise=None, n_restarts=n_restarts
        ),
        "PCE": lambda: UnitPCE(),
        "Quad": lambda: LinearRegression(quadratic=True),
        "Mean": lambda: MeanPredictor(),
    }


def scalar_scores(
    factory, Utr: np.ndarray, ytr: np.ndarray, Ute: np.ndarray, yte: np.ndarray
) -> dict[str, float]:
    m = factory().fit(Utr, ytr)
    mu, sd = m.predict(Ute, return_std=True)
    return {
        "q2": float(q2(yte[:, None], mu[:, None])[0]),
        "rmse": float(rmse(yte[:, None], mu[:, None])[0]),
        "cov68": float(coverage(yte, mu, sd, 0.68)),
        "cov95": float(coverage(yte, mu, sd, 0.95)),
    }


def fit_scalar_models(
    Utr: np.ndarray,
    Ytr: dict[str, np.ndarray],
    Ute: np.ndarray,
    Yte: dict[str, np.ndarray],
    sizes: list[int],
    factories: dict[str, Any],
    cv_folds: int = 10,
) -> dict[str, Any]:
    """Learning curves (test set), CV and test scores at the largest size per model and output."""
    out: dict[str, Any] = {"lc": {}, "cv": {}, "test": {}, "fit_time": {}}
    for name, fac in factories.items():
        for s in Ytr:
            lc = []
            for n in sizes:
                t0 = time.perf_counter()
                sc = scalar_scores(fac, Utr[:n], Ytr[s][:n], Ute, Yte[s])
                sc["n"], sc["time"] = n, time.perf_counter() - t0
                lc.append(sc)
            out["lc"][(name, s)] = lc
            out["test"][(name, s)] = lc[-1]
            cv = cross_validate(fac, Utr[: sizes[-1]], Ytr[s][: sizes[-1]], k=cv_folds, seed=0)
            out["cv"][(name, s)] = {
                k: float(cv[k][0]) for k in ("q2", "rmse", "coverage68", "coverage95")
            }
    return out


def wnorm2(E: np.ndarray, W) -> np.ndarray:
    return np.einsum("ij,ij->i", np.asarray((W @ E.T).T), E)


def field_surrogate(W, n_modes: int, n_restarts: int = 1) -> FieldSurrogate:
    return FieldSurrogate(
        WeightedPOD(W=W),
        lambda: GaussianProcess(kernel="matern52", ard=True, noise=None, n_restarts=n_restarts),
        n_modes=n_modes,
    )


def field_scores(Utr, Ftr, Ute, Fte, W, n_modes, n_restarts=1) -> dict[str, Any]:
    fs = field_surrogate(W, n_modes, n_restarts).fit(Utr, Ftr)
    mu, sd = fs.predict(Ute, return_std=True)
    err = wnorm2(Fte - mu, W)
    tot = wnorm2(Fte - Fte.mean(axis=0), W)
    z68, z95 = 0.9944578832097535, 1.959963984540054  # norm.ppf(0.84), norm.ppf(0.975)
    r = np.abs(Fte - mu) / np.where(sd > 0, sd, np.inf)
    return {
        "q2_w": float(1.0 - err.sum() / tot.sum()),
        "rmse_w": float(np.sqrt(err.mean())),
        "cov68": float((r <= z68).mean()),
        "cov95": float((r <= z95).mean()),
        "q2_w_per_sample_min": float(1.0 - (err / tot.mean()).max()),
        "trunc_q2": float(1.0 - fs.reducer_.reconstruction_error(Fte) / tot.sum()),
        "fs": fs,
    }


def field_cv(Utr, Ftr, W, n_modes, k=5, seed=0, n_restarts=1) -> dict[str, float]:
    """K-fold CV Q2 in the W norm (own loop to reuse ``field_scores`` machinery)."""
    n = len(Utr)
    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    mu = np.empty_like(Ftr)
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        mu[te] = field_surrogate(W, n_modes, n_restarts).fit(Utr[tr], Ftr[tr]).predict(Utr[te])
    err = wnorm2(Ftr - mu, W)
    tot = wnorm2(Ftr - Ftr.mean(axis=0), W)
    return {"q2_w": float(1.0 - err.sum() / tot.sum()), "rmse_w": float(np.sqrt(err.mean()))}


def stage_surrogates(data: dict[str, Any], quick: bool = False) -> dict[str, Any]:

    space = make_space()
    tr, te = data["train"], data["test"]
    ok_tr, ok_te = tr.ok_mask, te.ok_mask
    Utr = space.to_unit(tr.X)[ok_tr]
    Ute = space.to_unit(te.X)[ok_te]
    res: dict[str, Any] = {"n_ok_train": int(ok_tr.sum()), "n_ok_test": int(ok_te.sum())}
    Ytr = {s: tr.scalars[s][ok_tr] for s in SCALARS}
    Yte = {s: te.scalars[s][ok_te] for s in SCALARS}
    log("scalar surrogates: learning curves + CV")
    res["scalar"] = fit_scalar_models(Utr, Ytr, Ute, Yte, LC_SIZES, make_factories())
    # log-transformed GP for the positive outputs (dp spans a factor ~ 4 -> product structure)
    res["scalar_log"] = {}
    for s in ("C_D", "dp", "L_a"):
        lc = []
        for n in LC_SIZES:
            m = GaussianProcess(noise=None, n_restarts=3).fit(Utr[:n], np.log(Ytr[s][:n]))
            mu = np.exp(m.predict(Ute))
            lc.append(
                {
                    "n": n,
                    "q2": float(q2(Yte[s][:, None], mu[:, None])[0]),
                    "rmse": float(rmse(Yte[s][:, None], mu[:, None])[0]),
                }
            )
        res["scalar_log"][s] = lc
    # fields
    model = CylinderModel(level=0)
    res["field"] = {}
    for f in FIELDS:
        log(f"field surrogate {f}")
        W = model.field_weights(f)
        okF = ok_tr
        Ftr, Fte = tr.fields[f][okF], te.fields[f][ok_te]
        pod = WeightedPOD(W=W).fit(Ftr[:N_PROD])
        cum = pod.explained_energy_ratio_
        k99999 = int(np.searchsorted(cum, 1 - 1e-5) + 1)
        k7 = int(np.searchsorted(cum, 1 - 1e-7) + 1)
        n_modes = int(min(max(k7, 8), 40))  # retained modes: 1e-7 energy residual, cap 40
        r: dict[str, Any] = {
            "cum_energy": cum[:60],
            "n_modes": n_modes,
            "k_99": int(np.searchsorted(cum, 0.99) + 1),
            "k_9999": int(np.searchsorted(cum, 0.9999) + 1),
            "k_99999": k99999,
        }
        lc = []
        for n in LC_SIZES:
            t0 = time.perf_counter()
            km = min(n_modes, n - 1)
            sc = field_scores(Utr[:n], Ftr[:n], Ute, Fte, W, km)
            sc.pop("fs")
            sc["n"], sc["modes"], sc["time"] = n, km, time.perf_counter() - t0
            lc.append(sc)
        r["lc"] = lc
        # production surrogate: CV (5-fold on N_PROD) + test scores + modes + stds for plots
        r["cv"] = field_cv(Utr[:N_PROD], Ftr[:N_PROD], W, n_modes)
        prod = field_scores(Utr[:N_PROD], Ftr[:N_PROD], Ute, Fte, W, n_modes)
        fs = prod.pop("fs")
        r["test"] = prod
        r["modes"] = fs.reducer_.modes_[:, :4].copy()
        r["mean"] = fs.reducer_.mean_.copy()
        mu = fs.predict(Ute)
        r["test_err_w"] = np.sqrt(
            wnorm2(Fte - mu, W) / np.maximum(wnorm2(Fte - Fte.mean(0), W).mean(), 1e-300)
        )
        res["field"][f] = r
        # POD energy + modes for learning-curve-size n_modes
    res["Utr_head"] = Utr[:N_PROD]
    return res


# ---------------------------------------------------------------------------------------------
# sensitivity
# ---------------------------------------------------------------------------------------------
def saltelli_unit(n: int, d: int, seed: int):
    """Saltelli blocks in unit coordinates (A, B, AB_i) from one scrambled Sobol sequence."""
    from scipy.stats import qmc

    S = qmc.Sobol(2 * d, scramble=True, seed=seed).random_base2(int(np.log2(n)))
    UA, UB = S[:, :d], S[:, d:]
    UAB = np.repeat(UA[None], d, axis=0)
    for i in range(d):
        UAB[i][:, i] = UB[:, i]
    return UA, UB, UAB


def sobol_on_surrogate(predict, d: int, n: int = 2**14, seed: int = 0, n_boot: int = 200):
    """Sobol indices of ``predict(U (N, d)) -> (N,) or (N, m)`` on a Saltelli design."""
    UA, UB, UAB = saltelli_unit(n, d, seed)
    y = np.asarray(predict(np.vstack([UA, UB, *UAB])))
    yA, yB = y[:n], y[n : 2 * n]
    yAB = y[2 * n :].reshape((d, n) + y.shape[1:])
    return sobol_from_saltelli(yA, yB, yAB, n_boot=n_boot, seed=seed)


def stage_sensitivity(data: dict[str, Any], sur: dict[str, Any]) -> dict[str, Any]:

    space = make_space()
    d = space.dim
    tr = data["train"]
    ok = tr.ok_mask
    Utr = space.to_unit(tr.X)[ok][:N_PROD]
    out: dict[str, Any] = {}
    # (1) surrogate-based Sobol (GP and PCE analytic) for the scalars
    gps = {
        s: GaussianProcess(noise=None, n_restarts=3).fit(Utr, tr.scalars[s][ok][:N_PROD])
        for s in SCALARS
    }
    pce = {s: UnitPCE().fit(Utr, tr.scalars[s][ok][:N_PROD]) for s in SCALARS}
    out["surrogate"], out["pce_analytic"] = {}, {}
    for s in SCALARS:
        r = sobol_on_surrogate(gps[s].predict, d, 2**14, seed=10)
        out["surrogate"][s] = r
        si = pce[s].pce.sobol_indices()
        out["pce_analytic"][s] = (
            {"S": si.first, "ST": si.total} if hasattr(si, "first") else {"S": si[0], "ST": si[1]}
        )
    # dp scaled by U_mean^2 is dimensionless: Sobol on the *dimensionless* surrogate
    Ubar2 = lambda U: (2.0 / 3.0 * space.from_unit(U)[:, 0]) ** 2  # noqa: E731
    out["surrogate"]["dp_over_U2"] = sobol_on_surrogate(
        lambda U: gps["dp"].predict(U) / Ubar2(U), d, 2**14, seed=10
    )
    # (2) solver-based Sobol (Saltelli n = 64)
    sal = data["saltelli"]
    n = 64
    okS = sal.ok_mask
    out["solver_n_dropped"] = int((~okS).sum())
    out["solver"] = {}
    for s in SCALARS:
        y = sal.scalars[s]
        yA, yB, yAB = y[:n], y[n : 2 * n], y[2 * n :].reshape(d, n)
        out["solver"][s] = sobol_from_saltelli(yA, yB, yAB, n_boot=500, seed=0)
    y = sal.scalars["dp"] / (2.0 / 3.0 * sal.X[:, 0]) ** 2
    out["solver"]["dp_over_U2"] = sobol_from_saltelli(
        y[:n], y[n : 2 * n], y[2 * n :].reshape(d, n), n_boot=500, seed=0
    )
    # (3) Morris on the solver (unit coordinates)
    mor = data["morris"]
    r = data["morris_U"].shape[0]
    out["morris"] = {}
    for s in SCALARS:
        Y = mor.scalars[s].reshape(r, d + 1)
        out["morris"][s] = morris_indices(data["morris_U"], Y, seed=0)
    Y = (mor.scalars["dp"] / (2.0 / 3.0 * mor.X[:, 0]) ** 2).reshape(r, d + 1)
    out["morris"]["dp_over_U2"] = morris_indices(data["morris_U"], Y, seed=0)
    # (4) per-node Sobol maps of |u| and of the normalised speed |u| / U_mean (FE-mass weighted
    # POD + GP); the normalised one removes the trivial U_max scaling
    log("per-node Sobol maps (speed, speed / U_mean)")
    model = CylinderModel(level=0)
    W = model.field_weights("speed")
    F = tr.fields["speed"][ok][:N_PROD]
    Ubar = (2.0 / 3.0) * tr.X[ok][:N_PROD, 0]
    out["map"] = sobol_map(F, W, Utr, d, model.node_coordinates("speed"))
    out["map_norm"] = sobol_map(F / Ubar[:, None], W, Utr, d, model.node_coordinates("speed"))
    return out


def sobol_map(F, W, Utr, d: int, coords, n_map: int = 512, n_modes: int = 20) -> dict[str, Any]:
    """Per-node first / total Sobol indices of a field from a POD + GP surrogate."""
    fs = field_surrogate(W, n_modes, n_restarts=2).fit(Utr, F)
    UA, UB, UAB = saltelli_unit(n_map, d, 21)
    Fp = fs.predict(np.vstack([UA, UB, *UAB]))
    yA, yB, yAB = Fp[:n_map], Fp[n_map : 2 * n_map], Fp[2 * n_map :].reshape(d, n_map, -1)
    res = sobol_from_saltelli(yA, yB, yAB, n_boot=10, seed=0)
    S0, ST0 = np.nan_to_num(res.S), np.nan_to_num(res.ST)  # NaN where Var = 0 (Dirichlet nodes)
    out = {"S": S0, "ST": ST0, "var": res.var, "coords": coords}
    # global (variance-weighted) mean index over the domain: aggregated Sobol of the field
    wv = np.asarray(W.diagonal()) * res.var
    out["S_agg"] = (S0 * wv).sum(axis=1) / wv.sum()
    out["ST_agg"] = (ST0 * wv).sum(axis=1) / wv.sum()
    return out


# ---------------------------------------------------------------------------------------------
# dimensional analysis (direct solver check)
# ---------------------------------------------------------------------------------------------
def stage_dimensional(data: dict[str, Any]) -> dict[str, Any]:
    ds, X = data["dim"], data["dim_X"]
    n_base = len(X) // 3
    out: dict[str, Any] = {"rows": []}
    ok = ds.ok_mask.reshape(n_base, 3)
    for i in range(n_base):
        idx = slice(3 * i, 3 * i + 3)
        if not ok[i].all():
            continue
        Re = reynolds(X[idx])
        row = {"Re": Re.tolist(), "U_max": X[idx, 0].tolist(), "nu": X[idx, 1].tolist()}
        for s in ("C_D", "C_L", "L_a"):
            v = ds.scalars[s][idx]
            row[s] = v.tolist()
        dp = ds.scalars["dp"][idx]
        row["dp"] = dp.tolist()
        row["dp_over_Ubar2"] = (dp / (2.0 / 3.0 * X[idx, 0]) ** 2).tolist()
        out["rows"].append(row)

    def spread(key: str) -> float:
        vals = np.array([r[key] for r in out["rows"]])
        return float(np.max(np.abs(vals - vals[:, :1]) / np.abs(vals[:, :1]).clip(1e-12)))

    def abs_spread(key: str) -> float:
        vals = np.array([r[key] for r in out["rows"]])
        return float(np.max(np.abs(vals - vals[:, :1])))

    out["max_rel_diff"] = {k: spread(k) for k in ("C_D", "L_a", "dp_over_Ubar2", "dp")}
    out["max_abs_diff"] = {k: abs_spread(k) for k in ("C_D", "C_L", "L_a", "dp_over_Ubar2", "dp")}
    return out


# ---------------------------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------------------------
def discretisation_bias(y_fine: np.ndarray, y_coarse: np.ndarray) -> dict[str, np.ndarray]:
    """Mean and variance of the discrepancy fine - coarse (n_pairs, k) (level-0 bias term)."""
    dlt = y_fine - y_coarse
    return {"mean": dlt.mean(axis=0), "var": dlt.var(axis=0, ddof=1), "delta": dlt}


class ObsPredictor:
    """Batched predictor theta_unit (n, k) -> (mean, var) of the selected observables.

    The surrogate (one multi-output GP, columns = ``obs``) takes the 5-d unit vector; the
    non-calibrated coordinates are held at ``u_fixed``. ``bias``/``bias_var`` (optional) add the
    level-0 -> fine discretisation discrepancy mean and variance."""

    def __init__(
        self,
        gp: GaussianProcess,
        cols: list[int],
        u_fixed: np.ndarray,
        sel: list[int],
        bias: np.ndarray | None = None,
        bias_var: np.ndarray | None = None,
        use_sur_var: bool = True,
    ) -> None:
        self.gp, self.cols, self.u_fixed, self.sel = gp, cols, u_fixed, sel
        self.bias, self.bias_var, self.use_sur_var = bias, bias_var, use_sur_var

    def __call__(self, th: np.ndarray):
        th = np.atleast_2d(th)
        U = np.tile(self.u_fixed, (th.shape[0], 1))
        U[:, self.cols] = th
        mu, sd = self.gp.predict(U, return_std=True)
        mu, var = mu[:, self.sel], sd[:, self.sel] ** 2
        if not self.use_sur_var:
            var = np.zeros_like(var)
        if self.bias is not None:
            mu = mu + self.bias[self.sel]
        if self.bias_var is not None:
            var = var + self.bias_var[self.sel]
        return mu, var


def build_posterior(pred: ObsPredictor, y_obs: np.ndarray, noise_sd: np.ndarray, k: int):
    like = GaussianLikelihood(y_obs, noise_sd**2, pred, batched=True)
    return LogPosterior(
        like, uniform_prior(np.zeros(k), np.ones(k)), bounds=(np.zeros(k), np.ones(k))
    )


def posterior_summary(samples_unit: np.ndarray, space: ParameterSpace, cols: list[int]) -> dict:
    """Posterior mean / sd / 95 % interval in physical units (+ Re)."""
    S = samples_unit.reshape(-1, samples_unit.shape[-1])
    Uf = np.tile(0.5, (len(S), space.dim))
    Uf[:, cols] = S
    X = space.from_unit(Uf)
    out = {}
    for c in cols:
        v = X[:, c]
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[space.names[c]] = {
            "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)),
            "lo": float(lo),
            "hi": float(hi),
        }
    re = reynolds(X)
    out["Re"] = {
        "mean": float(re.mean()),
        "sd": float(re.std(ddof=1)),
        "lo": float(np.percentile(re, 2.5)),
        "hi": float(np.percentile(re, 97.5)),
    }
    return out


def continuation_map(
    pred: ObsPredictor,
    y_obs: np.ndarray,
    noise_sd: np.ndarray,
    k: int,
    seed: int = 0,
    scales: tuple[float, ...] = (1000.0, 100.0, 10.0, 1.0),
    n_prior: int = 4000,
) -> tuple[np.ndarray, LogPosterior]:
    """MAP of a very peaked posterior by noise continuation.

    Plain multi-start L-BFGS-B from prior draws gets trapped on the flat (log-posterior ~ -1e8)
    plateau when the noise is tiny; here the noise sd is inflated by ``scales`` (largest first),
    the optimum of each stage starts the next, and the first stage starts from the best of
    ``n_prior`` prior draws. Returns (MAP in unit coordinates, final LogPosterior)."""
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    x = None
    for sc in scales:
        post = build_posterior(pred, y_obs, noise_sd * sc, k)
        if x is None:
            U = rng.random((n_prior, k))
            x = U[np.argmax(post.batch(U))]

        def obj(z, post=post):
            v = post(z)
            return -v if np.isfinite(v) else 1e100

        res = minimize(obj, x, method="L-BFGS-B", bounds=[(0.0, 1.0)] * k)
        x = res.x
        if sc <= 10.0:
            res = minimize(
                obj,
                x,
                method="Nelder-Mead",
                options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 200 * k},
            )
            x = np.clip(res.x, 0.0, 1.0)
    return x, build_posterior(pred, y_obs, noise_sd, k)


def init_walkers(post: LogPosterior, xm: np.ndarray, n: int, rng: np.random.Generator):
    """Walkers around the MAP with the Laplace covariance (diagonal fallback), inside the box."""
    k = xm.size
    cov = None
    try:
        lap = laplace_approximation(
            post, (np.zeros(k), np.ones(k)), n_starts=1, x0=xm, rel_step=1e-4
        )
        if np.all(np.isfinite(lap.cov)) and np.all(np.linalg.eigvalsh(lap.cov) > 0):
            cov = lap.cov
    except Exception:  # noqa: BLE001 - fall back to a small isotropic ball
        cov = None
    if cov is None:
        cov = (1e-3) ** 2 * np.eye(k)
    w0 = xm + rng.multivariate_normal(np.zeros(k), cov, size=n) * 0.5
    w0 = np.clip(w0, 1e-9, 1 - 1e-9)
    ok = np.isfinite(post.batch(w0))
    return np.where(ok[:, None], w0, xm)


def run_engines(
    post: LogPosterior,
    k: int,
    seed: int = 0,
    n_draws: int = 3000,
    n_burn: int = 2000,
    n_chains: int = 4,
    n_smc: int = 2000,
    do_am: bool = True,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    lap = laplace_approximation(post, (np.zeros(k), np.ones(k)), n_starts=8, seed=seed)
    out["laplace"] = lap
    if do_am:
        rng = np.random.default_rng(seed + 1)
        x0 = []
        while len(x0) < n_chains:  # dispersed starts: inflated Laplace Gaussian, inside the box
            c = rng.multivariate_normal(lap.mean, 4.0 * lap.cov)
            if np.isfinite(post(c)):
                x0.append(c)
        out["am"] = adaptive_metropolis(
            post, np.array(x0), n_draws=n_draws, n_burn=n_burn, prop_cov=lap.cov * 0.5, seed=seed
        )
        out["am_rhat"] = split_rhat(out["am"].samples)
        out["am_ess"] = effective_sample_size(out["am"].samples)
    if n_smc:
        out["smc"] = smc_sampler(
            lambda X: post.loglik.log_prob_batch(X),
            lambda X: post.logprior(X),
            lambda n, rng: rng.random((n, k)),
            n_particles=n_smc,
            seed=seed + 2,
        )
    return out


def stage_calibration(data: dict[str, Any], sur: dict[str, Any]) -> dict[str, Any]:
    space = make_space()
    tr = data["train"]
    ok = tr.ok_mask
    Utr = space.to_unit(tr.X)[ok][:N_PROD]
    obs_names = ["C_D", "dp", "L_a", "C_L"]
    Y = np.column_stack([tr.scalars[s][ok][:N_PROD] for s in obs_names])
    log("calibration: multi-output GP on observables")
    gp = GaussianProcess(noise=None, n_restarts=3).fit(Utr, Y)
    cols = [NAMES.index(n) for n in CAL_NAMES]
    u_fixed = space.to_unit(np.array([[TRUTH[n] for n in NAMES]]))[0]
    prior_sd = Y.std(axis=0, ddof=1)
    noise_sd = NOISE_FRAC * prior_sd
    # level-2 bias from 16 pairs
    p0, p2 = data["pair2_l0"], data["pair2_l2"]
    okp = p0.ok_mask & p2.ok_mask
    y0 = np.column_stack([p0.scalars[s][okp] for s in obs_names])
    y2 = np.column_stack([p2.scalars[s][okp] for s in obs_names])
    bias2 = discretisation_bias(y2, y0)
    # truth observation (level 2) + noise
    t2 = data["truth_l2"]
    y_true = np.array([t2.scalars[s][0] for s in obs_names])
    rng = np.random.default_rng(123)
    y_obs = y_true + noise_sd * rng.standard_normal(len(obs_names))
    out: dict[str, Any] = {
        "obs_names": obs_names,
        "y_true": y_true,
        "y_obs": y_obs,
        "noise_sd": noise_sd,
        "bias2": bias2,
        "prior_sd": prior_sd,
        "truth_unit": u_fixed[cols],
        "level0_at_truth": np.array([data["truth_l0"].scalars[s][0] for s in obs_names]),
        "n_pairs": int(okp.sum()),
        "gp_lengthscales": gp.lengthscales_,
    }
    variants = {"C_D": [0], "C_D+dp": [0, 1], "C_D+dp+L_a": [0, 1, 2], "all4": [0, 1, 2, 3]}
    out["variants"] = {}
    for vname, sel in variants.items():
        log(f"calibration variant {vname}")
        pred = ObsPredictor(gp, cols, u_fixed, sel, out["bias2"]["mean"], out["bias2"]["var"])
        post = build_posterior(pred, y_obs[sel], noise_sd[sel], len(cols))
        eng = run_engines(post, len(cols), seed=7, do_am=(vname == "all4"), n_smc=2000)
        v: dict[str, Any] = {
            "sel": sel,
            "smc": eng["smc"].particles,
            "smc_logZ": eng["smc"].log_evidence,
            "laplace_mean": eng["laplace"].mean,
            "laplace_cov": eng["laplace"].cov,
        }
        if "am" in eng:
            v.update(
                am=eng["am"].samples,
                am_acc=eng["am"].acceptance,
                rhat=eng["am_rhat"],
                ess=eng["am_ess"],
            )
        out["variants"][vname] = v
    # ablation on the main truth: with / without bias term, with / without surrogate variance,
    # at several noise levels (same noise realisation scaled), SMC engine
    out["ablation"] = {}
    sel = variants["all4"]
    z = (y_obs - y_true) / noise_sd  # standardised noise draw reused at every level
    for frac in NOISE_ABLATION:
        nsd = frac * prior_sd
        yo = y_true + nsd * z
        for tag, kw in (
            ("full", {}),
            ("nobias", {"bias": None, "bias_var": None}),
            ("nosurvar", {"use_sur_var": False}),
        ):
            pred = ObsPredictor(
                gp,
                cols,
                u_fixed,
                sel,
                kw.get("bias", out["bias2"]["mean"]) if "bias" in kw else out["bias2"]["mean"],
                kw.get("bias_var", out["bias2"]["var"])
                if "bias_var" in kw
                else out["bias2"]["var"],
                use_sur_var=kw.get("use_sur_var", True),
            )
            post = build_posterior(pred, yo[sel], nsd[sel], len(cols))
            eng = run_engines(post, len(cols), seed=7, do_am=False, n_smc=2000)
            out["ablation"][(frac, tag)] = eng["smc"].particles
    out["cols"] = cols
    out["gp"] = gp
    return out


def _cov_init() -> None:
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def _cov_task(args) -> np.ndarray:
    """One synthetic-truth inversion (process-pool task): MAP continuation + ensemble sampler."""
    gp, cols, u_fixed, y_true, noise_sd, bias, use_var, j = args
    k = len(cols)
    pred = ObsPredictor(
        gp,
        cols,
        u_fixed,
        [0, 1, 2, 3],
        None if bias is None else bias["mean"],
        None if bias is None else bias["var"],
        use_sur_var=use_var,
    )
    rng = np.random.default_rng(1000 + j)
    y_obs = y_true + noise_sd * rng.standard_normal(len(y_true))
    xm, post = continuation_map(pred, y_obs, noise_sd, k, seed=j)
    w0 = init_walkers(post, xm, 32, rng)
    ch = ensemble_sampler(post.batch, w0, n_draws=300, n_burn=300, thin=2, vectorized=True, seed=j)
    return ch.samples.reshape(-1, k)


def stage_coverage(
    data: dict[str, Any], sur: dict[str, Any], cal: dict[str, Any], n_workers: int = 6
) -> dict[str, Any]:
    """Coverage of 50/80/95 % intervals over 24 level-1 synthetic truths, with and without bias."""
    space = make_space()
    gp, cols = cal["gp"], cal["cols"]
    obs_names = cal["obs_names"]
    p0, p1 = data["pair1_l0"], data["pair1_l1"]
    okp = p0.ok_mask & p1.ok_mask
    y0 = np.column_stack([p0.scalars[s][okp] for s in obs_names])
    y1 = np.column_stack([p1.scalars[s][okp] for s in obs_names])
    bias1 = discretisation_bias(y1, y0)
    cv = data["cov_l1"]
    okc = cv.ok_mask
    Xc = cv.X[okc]
    Yc = np.column_stack([cv.scalars[s][okc] for s in obs_names])
    prior_sd = cal["prior_sd"]
    levels = (0.5, 0.8, 0.95)
    res: dict[str, Any] = {
        "bias1": bias1,
        "n_truths": int(okc.sum()),
        "levels": levels,
        "noise_fracs": NOISE_COVERAGE,
    }
    Utruth = space.to_unit(Xc)
    variants = (
        ("bias", True, True),
        ("nobias", False, True),
        ("bias_nosurvar", True, False),
    )
    tasks = []
    for frac in NOISE_COVERAGE:
        for _tag, use_bias, use_var in variants:
            for j in range(len(Xc)):
                tasks.append(
                    (
                        gp,
                        cols,
                        Utruth[j].copy(),
                        Yc[j],
                        frac * prior_sd,
                        bias1 if use_bias else None,
                        use_var,
                        j,
                    )
                )
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    ctx = mp.get_context("forkserver")
    with ProcessPoolExecutor(n_workers, mp_context=ctx, initializer=_cov_init) as pool:
        futs = [pool.submit(_cov_task, t) for t in tasks]
        for n_done, f in enumerate(futs, 1):
            f.result()
            if n_done % 12 == 0:
                log(f"coverage tasks {n_done}/{len(futs)}")
        out = [f.result() for f in futs]
    i = 0
    for frac in NOISE_COVERAGE:
        for tag, _, _ in variants:
            samples = out[i : i + len(Xc)]
            i += len(Xc)
            cov = empirical_coverage(Utruth[:, cols], samples, levels)
            res[(frac, tag)] = {
                "coverage": cov,
                "samples_sd": np.array([s_.std(axis=0) for s_ in samples]),
            }
            log(f"coverage noise {frac} {tag}: {np.round(cov.mean(axis=1), 2).tolist()}")
    res["truths_unit"] = Utruth[:, cols]
    return res


# ---------------------------------------------------------------------------------------------
# figures and tables
# ---------------------------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 110,
            "font.size": 9,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )
    return plt


COL = {"GP": "C0", "PCE": "C1", "Quad": "C2", "Mean": "C7"}
PLAB = {
    "U_max": r"$U_{max}$",
    "nu": r"$\nu$",
    "inflow_asym": r"$\alpha$",
    "radius": "$r$",
    "yc": r"$y_c$",
}


def fig_parity(data, plt):
    space = make_space()
    tr, te = data["train"], data["test"]
    Utr = space.to_unit(tr.X)[tr.ok_mask][:N_PROD]
    Ute = space.to_unit(te.X)[te.ok_mask]
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5))
    for j, s in enumerate(SCALARS):
        ytr, yte = tr.scalars[s][tr.ok_mask][:N_PROD], te.scalars[s][te.ok_mask]
        for r, (nm, fac) in enumerate(
            (("GP", make_factories()["GP"]), ("PCE", make_factories()["PCE"]))
        ):
            m = fac().fit(Utr, ytr)
            mu, sd = m.predict(Ute, return_std=True)
            a = ax[r, j]
            a.errorbar(
                yte, mu, yerr=1.96 * sd, fmt=".", ms=3, alpha=0.5, elinewidth=0.5, color=COL[nm]
            )
            lo, hi = yte.min(), yte.max()
            a.plot([lo, hi], [lo, hi], "k-", lw=0.8)
            a.set_title(f"{nm}: {s}, Q2={q2(yte[:, None], mu[:, None])[0]:.5f}")
            a.set_xlabel("solver"), a.set_ylabel("surrogate")
    fig.tight_layout()
    fig.savefig(FIG / "parity_scalars.png")
    plt.close(fig)


def fig_learning(sur, plt):
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for j, s in enumerate(SCALARS):
        for nm in ("GP", "PCE", "Quad", "Mean"):
            lc = sur["scalar"]["lc"][(nm, s)]
            ax[j].loglog(
                [c["n"] for c in lc],
                [max(1 - c["q2"], 1e-12) for c in lc],
                "o-",
                color=COL[nm],
                label=nm,
            )
        if s in sur["scalar_log"]:
            lc = sur["scalar_log"][s]
            ax[j].loglog(
                [c["n"] for c in lc],
                [max(1 - c["q2"], 1e-12) for c in lc],
                "s--",
                color="C3",
                label="GP on log y",
            )
        ax[j].set_title(s), ax[j].set_xlabel("training runs n"), ax[j].set_ylabel("1 - Q2 (test)")
        ax[j].set_xticks(LC_SIZES, [str(n) for n in LC_SIZES], fontsize=7)
        ax[j].minorticks_off()
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves_scalars.png")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for f in FIELDS:
        lc = sur["field"][f]["lc"]
        ax[0].loglog([c["n"] for c in lc], [max(1 - c["q2_w"], 1e-12) for c in lc], "o-", label=f)
        ax[1].semilogx([c["n"] for c in lc], [c["cov95"] for c in lc], "o-", label=f)
    ax[0].set_xlabel("training runs n"), ax[0].set_ylabel("1 - Q2_W (test, FE-mass norm)")
    ax[0].legend(), ax[0].set_title("field surrogates (POD + GP)")
    ax[1].axhline(0.95, color="k", ls="--"), ax[1].set_ylabel("pointwise 95 % coverage")
    ax[1].set_xlabel("training runs n"), ax[1].set_title("coverage of predictive intervals")
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves_fields.png")
    plt.close(fig)


def fig_pod(sur, plt):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for f in FIELDS:
        cum = sur["field"][f]["cum_energy"]
        ax.semilogy(np.arange(1, len(cum) + 1), np.maximum(1 - cum, 1e-16), "o-", ms=3, label=f)
    ax.set_xlabel("number of POD modes"), ax.set_ylabel("1 - captured energy (FE-mass norm)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "pod_energy.png")
    plt.close(fig)


def _tri():
    import matplotlib.tri as mtri

    from ufe.mesh.dfg import make_reference_mesh

    m = make_reference_mesh(0)
    return m, mtri.Triangulation(m.points[:, 0], m.points[:, 1], m.triangles)


def tricontour(ax, tri, v, nv, cmap="RdBu_r", sym=True, levels=21, title=""):
    vv = np.asarray(v)[:nv]
    vmax = np.nanmax(np.abs(vv)) if sym else None
    kw = {"vmin": -vmax, "vmax": vmax} if sym else {}
    h = ax.tricontourf(tri, vv, levels=levels, cmap=cmap, **kw)
    ax.set_aspect("equal"), ax.set_title(title, fontsize=8)
    ax.set_xlim(0, 1.0), ax.set_ylim(0, 0.41), ax.grid(False)
    return h


def fig_modes(sur, plt):
    m, tri = _tri()
    nv = m.points.shape[0]
    fields = ["u_x", "u_y", "p", "vorticity"]
    fig, ax = plt.subplots(len(fields), 3, figsize=(13, 7.5))
    for i, f in enumerate(fields):
        modes = sur["field"][f]["modes"]
        for k in range(3):
            h = tricontour(ax[i, k], tri, modes[:, k], nv, title=f"{f}: POD mode {k + 1}")
            fig.colorbar(h, ax=ax[i, k], fraction=0.03)
    fig.tight_layout()
    fig.savefig(FIG / "pod_modes.png")
    plt.close(fig)


def _ci_err(res, which):
    v = getattr(res, which)
    c = getattr(res, which + "_conf")
    return np.vstack([np.maximum(v - c[0], 0), np.maximum(c[1] - v, 0)])


def fig_sobol(sens, plt):
    keys = SCALARS + ["dp_over_U2"]
    fig, ax = plt.subplots(2, 5, figsize=(17, 6.2), sharey="row")
    x = np.arange(len(NAMES))
    for j, s in enumerate(keys):
        for r, which in enumerate(("S", "ST")):
            a = ax[r, j]
            g, sv = sens["surrogate"][s], sens["solver"][s]
            a.bar(
                x - 0.2,
                getattr(g, which),
                0.4,
                yerr=_ci_err(g, which),
                capsize=2,
                label="GP surrogate (n=16384 x 7)",
                color="C0",
            )
            a.bar(
                x + 0.2,
                getattr(sv, which),
                0.4,
                yerr=_ci_err(sv, which),
                capsize=2,
                label="solver (n=64 x 7)",
                color="C3",
            )
            a.set_xticks(x, [PLAB[n] for n in NAMES])
            a.set_title(f"{which}: {s}")
            if which == "S":
                a.set_ylim(-0.7, 1.4)
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "sobol_bars.png")
    plt.close(fig)


def fig_morris(sens, plt):
    keys = SCALARS + ["dp_over_U2"]
    fig, ax = plt.subplots(1, 5, figsize=(16, 3.4))
    for j, s in enumerate(keys):
        r = sens["morris"][s]
        ax[j].errorbar(r.mu_star, r.sigma, xerr=_morris_err(r), fmt="o")
        for i, n in enumerate(NAMES):
            ax[j].annotate(
                n, (r.mu_star[i], r.sigma[i]), textcoords="offset points", xytext=(4, 4), fontsize=7
            )
        ax[j].set_xlabel("mu* (unit coordinates)"), ax[j].set_ylabel("sigma"), ax[j].set_title(s)
    fig.tight_layout()
    fig.savefig(FIG / "morris.png")
    plt.close(fig)


def _morris_err(r):
    return np.vstack(
        [np.maximum(r.mu_star - r.mu_star_conf[0], 0), np.maximum(r.mu_star_conf[1] - r.mu_star, 0)]
    )


def fig_sobol_map(sens, plt):
    m, tri = _tri()
    nv = m.points.shape[0]
    for key, lab, fname in (
        ("map", "|u|", "sobol_map_speed.png"),
        ("map_norm", "|u|/U_mean", "sobol_map_speed_normalised.png"),
    ):
        mp = sens[key]
        fig, ax = plt.subplots(2, 3, figsize=(15, 6))
        for i, n in enumerate(NAMES):
            h = tricontour(
                ax.flat[i],
                tri,
                np.clip(mp["S"][i], 0, 1),
                nv,
                cmap="viridis",
                sym=False,
                title=f"first-order Sobol of {lab}: {n}",
            )
            h.set_clim(0, 1)
            fig.colorbar(h, ax=ax.flat[i], fraction=0.03)
        h = tricontour(
            ax.flat[5],
            tri,
            np.log10(np.maximum(mp["var"][:nv], 1e-12)),
            nv,
            cmap="magma",
            sym=False,
            title=f"log10 Var[{lab}]",
        )
        fig.colorbar(h, ax=ax.flat[5], fraction=0.03)
        fig.tight_layout()
        fig.savefig(FIG / fname)
        plt.close(fig)


def _phys(samples, space, cols):
    S = samples.reshape(-1, samples.shape[-1])
    Uf = np.tile(0.5, (len(S), space.dim))
    Uf[:, cols] = S
    return space.from_unit(Uf)


def fig_posteriors(cal, plt):
    space = make_space()
    cols = cal["cols"]
    truth = np.array([TRUTH[n] for n in NAMES])
    cases = [("C_D", "grey"), ("C_D+dp", "C0"), ("C_D+dp+L_a", "C2"), ("all4", "C3")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for name, c in cases:
        X = _phys(cal["variants"][name]["smc"], space, cols)
        ax[0, 0].plot(X[::4, 0], X[::4, 1] * 1e3, ".", ms=2, color=c, alpha=0.4, label=name)
        ax[0, 1].hist(reynolds(X), bins=50, density=True, histtype="step", color=c, label=name)
        ax[0, 2].hist(X[:, 3], bins=40, density=True, histtype="step", color=c, label=name)
        ax[1, 0].hist(X[:, 2], bins=40, density=True, histtype="step", color=c, label=name)
        ax[1, 1].plot(X[::4, 3], X[::4, 0], ".", ms=2, color=c, alpha=0.4)
        ax[1, 2].plot(X[::4, 3], X[::4, 2], ".", ms=2, color=c, alpha=0.4)
    ax[0, 0].plot(truth[0], truth[1] * 1e3, "k*", ms=12)
    ax[0, 0].set_xlabel("U_max"), ax[0, 0].set_ylabel("nu x 1e3"), ax[0, 0].legend(markerscale=5)
    ax[0, 0].set_title("posterior (SMC) in (U_max, nu): C_D alone constrains Re only")
    ax[0, 1].axvline(reynolds(truth[None])[0], color="k"), ax[0, 1].set_xlabel("Re")
    ax[0, 1].legend(), ax[0, 1].set_title("Reynolds number")
    ax[0, 2].axvline(truth[3], color="k"), ax[0, 2].set_xlabel("radius [m]")
    ax[1, 0].axvline(truth[2], color="k"), ax[1, 0].set_xlabel("inflow_asym")
    ax[1, 1].plot(truth[3], truth[0], "k*", ms=12), ax[1, 1].set_xlabel("radius")
    ax[1, 1].set_ylabel("U_max")
    ax[1, 2].plot(truth[3], truth[2], "k*", ms=12), ax[1, 2].set_xlabel("radius")
    ax[1, 2].set_ylabel("inflow_asym")
    fig.tight_layout()
    fig.savefig(FIG / "posteriors_identifiability.png")
    plt.close(fig)
    # engine comparison + bias / surrogate-variance ablation (all four observables)
    v = cal["variants"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    from scipy.stats import norm

    for j, c in enumerate(cols):
        nm = NAMES[c]
        for lab, samp, col in (
            ("AM", v["all4"]["am"], "C0"),
            ("SMC", v["all4"]["smc"], "C1"),
            ("SMC no bias term", cal["ablation"][(NOISE_FRAC, "nobias")], "C3"),
            ("SMC no surrogate var", cal["ablation"][(NOISE_FRAC, "nosurvar")], "C4"),
        ):
            X = _phys(samp, space, cols)[:, c]
            ax[j].hist(X, bins=50, density=True, histtype="step", color=col, label=lab)
        mu = v["all4"]["laplace_mean"]
        sd = np.sqrt(np.diag(v["all4"]["laplace_cov"]))
        Xl = _phys(np.vstack([mu - 2 * sd, mu, mu + 2 * sd]), space, cols)[:, c]
        ax[j].axvline(truth[c], color="k"), ax[j].set_xlabel(nm)
        ax[j].plot(Xl, [0, 0, 0], "k|", ms=12)
        _ = norm
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "posterior_engines.png")
    plt.close(fig)
    # AM traces
    am = v["all4"]["am"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 2.8))
    for j in range(am.shape[2]):
        for c in range(am.shape[0]):
            ax[j].plot(am[c, :, j], lw=0.4)
        ax[j].set_title(f"AM trace (unit coord) {CAL_NAMES[j]}")
    fig.tight_layout()
    fig.savefig(FIG / "am_traces.png")
    plt.close(fig)


def fig_coverage(cov, plt):
    fr = cov["noise_fracs"]
    fig, ax = plt.subplots(1, len(fr), figsize=(5 * len(fr), 4.2), squeeze=False)
    lv = np.array(cov["levels"])
    for i, f in enumerate(fr):
        a = ax[0, i]
        a.plot([0, 1], [0, 1], "k--", lw=0.8)
        for tag, c, lab in (
            ("bias", "C0", "bias term + surrogate var"),
            ("nobias", "C3", "no bias term"),
            ("bias_nosurvar", "C2", "bias term, no surrogate var"),
        ):
            a.plot(lv, cov[(f, tag)]["coverage"].mean(axis=1), "o-", color=c, label=lab)
        a.set_xlabel("nominal credible level")
        a.set_ylabel(f"empirical coverage ({cov['n_truths']} truths x 4 params)")
        a.set_title(f"noise sd = {100 * f:.2f} % of prior sd")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "coverage.png")
    plt.close(fig)


def fig_bias(cal, plt):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(cal["obs_names"]))
    b = cal["bias2"]
    ax.bar(x - 0.27, np.abs(b["mean"]) / cal["noise_sd"], 0.27, label="|mean(L2 - L0)| / noise sd")
    ax.bar(x, np.sqrt(b["var"]) / cal["noise_sd"], 0.27, label="sd(L2 - L0) / noise sd")
    ax.bar(x + 0.27, np.ones_like(x, float), 0.27, label="noise sd", color="grey")
    ax.set_xticks(x, cal["obs_names"]), ax.set_yscale("log"), ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "discretisation_bias.png")
    plt.close(fig)


def fig_dimensional(dim, plt):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for r in dim["rows"]:
        ax[0].plot(r["U_max"], r["C_D"], "o-", ms=3)
        ax[1].plot(r["U_max"], r["dp"], "o-", ms=3)
    ax[0].set_xlabel("U_max (with nu rescaled to keep Re)"), ax[0].set_ylabel("C_D")
    ax[1].set_xlabel("U_max (same Re)"), ax[1].set_ylabel("dp (dimensional)")
    ax[0].set_title("C_D: constant on each Re line"), ax[1].set_title("dp grows like U_max^2")
    fig.tight_layout()
    fig.savefig(FIG / "dimensional_check.png")
    plt.close(fig)


def make_figures(data, sur, sens, dim, cal, cov) -> None:
    plt = _plt()
    fig_parity(data, plt)
    fig_learning(sur, plt)
    fig_pod(sur, plt)
    fig_modes(sur, plt)
    fig_sobol(sens, plt)
    fig_morris(sens, plt)
    fig_sobol_map(sens, plt)
    fig_posteriors(cal, plt)
    fig_coverage(cov, plt)
    fig_bias(cal, plt)
    fig_dimensional(dim, plt)


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def make_tables(data, sur, sens, dim, cal, cov) -> str:
    T: list[str] = []
    # failed-run accounting
    names = {
        "train": "train (Sobol)",
        "test": "test (LHS)",
        "saltelli": "Saltelli n=64",
        "morris": "Morris r=20",
        "dim": "Re-collapse pairs",
        "pair1_l0": "pairs L0 (32)",
        "pair1_l1": "pairs L1 (32)",
        "pair2_l0": "pairs L0 (16)",
        "pair2_l2": "pairs L2 (16)",
        "cov_l1": "coverage truths L1 (24)",
        "truth_l2": "truth L2",
        "shed": "unsteady check",
    }
    rows = []
    for k, lab in names.items():
        ds = data.get(k)
        if ds is None:
            continue
        sm = ds.summary()
        wt = np.array([i.get("wall_time", np.nan) for i in ds.info], float)
        rows.append(
            [
                lab,
                sm["total"],
                sm.get("OK", 0),
                sm["total"] - sm.get("OK", 0),
                f"{np.nanmedian(wt):.1f}",
                f"{np.nansum(wt):.0f}",
            ]
        )
    T.append(
        "### Run accounting\n\n"
        + md_table(["campaign", "runs", "OK", "failed", "median wall [s]", "total CPU [s]"], rows)
    )
    # scalar scores
    rows = []
    for s in SCALARS:
        for nm in ("GP", "PCE", "Quad", "Mean"):
            cv = sur["scalar"]["cv"][(nm, s)]
            te = sur["scalar"]["test"][(nm, s)]
            rows.append(
                [
                    s,
                    nm,
                    f"{cv['q2']:.6f}",
                    f"{cv['rmse']:.3g}",
                    f"{cv['coverage95']:.2f}",
                    f"{te['q2']:.6f}",
                    f"{te['rmse']:.3g}",
                    f"{te['cov68']:.2f}",
                    f"{te['cov95']:.2f}",
                ]
            )
    T.append(
        f"### Scalar surrogates (CV and test scores; training n = {LC_SIZES[-1]})\n\n"
        + md_table(
            [
                "output",
                "model",
                "CV Q2",
                "CV RMSE",
                "CV cov95",
                "test Q2",
                "test RMSE",
                "test cov68",
                "test cov95",
            ],
            rows,
        )
    )
    # learning curves
    rows = []
    for s in SCALARS:
        for nm in ("GP", "PCE", "Quad"):
            rows.append([s, nm] + [f"{c['q2']:.5f}" for c in sur["scalar"]["lc"][(nm, s)]])
        if s in sur["scalar_log"]:
            rows.append([s, "GP(log y)"] + [f"{c['q2']:.5f}" for c in sur["scalar_log"][s]])
    T.append(
        "### Learning curves: test Q2 vs training size\n\n"
        + md_table(["output", "model"] + [f"n={n}" for n in LC_SIZES], rows)
    )
    # fields
    rows = []
    for f in FIELDS:
        r = sur["field"][f]
        rows.append(
            [
                f,
                r["n_modes"],
                f"{r['k_99']}/{r['k_9999']}/{r['k_99999']}",
                f"{r['cv']['q2_w']:.5f}",
                f"{r['test']['q2_w']:.5f}",
                f"{r['test']['trunc_q2']:.6f}",
                f"{r['test']['cov68']:.2f}",
                f"{r['test']['cov95']:.2f}",
            ]
        )
    T.append(
        f"### Field surrogates (POD + GP, n = {N_PROD})\n\n"
        + md_table(
            [
                "field",
                "modes",
                "k for 99/99.99/99.999 % energy",
                "5-fold CV Q2_W",
                "test Q2_W",
                "POD-truncation Q2_W (test)",
                "cov68 (pointwise)",
                "cov95 (pointwise)",
            ],
            rows,
        )
    )
    rows = []
    for f in FIELDS:
        rows.append([f] + [f"{c['q2_w']:.5f}" for c in sur["field"][f]["lc"]])
    T.append(
        "### Field learning curves: test Q2_W\n\n"
        + md_table(["field"] + [f"n={n}" for n in LC_SIZES], rows)
    )
    # sobol
    rows = []
    for s in SCALARS + ["dp_over_U2"]:
        for src in ("surrogate", "solver"):
            r = sens[src][s]
            rows.append(
                [s, src]
                + [f"{r.S[i]:.3f} [{r.S_conf[0][i]:.3f},{r.S_conf[1][i]:.3f}]" for i in range(5)]
            )
    T.append(
        "### Sobol first-order indices (95 % bootstrap CI)\n\n"
        + md_table(["output", "source"] + NAMES, rows)
    )
    rows = []
    for s in SCALARS + ["dp_over_U2"]:
        for src in ("surrogate", "solver"):
            r = sens[src][s]
            rows.append(
                [s, src]
                + [f"{r.ST[i]:.3f} [{r.ST_conf[0][i]:.3f},{r.ST_conf[1][i]:.3f}]" for i in range(5)]
            )
    T.append(
        "### Sobol total indices (95 % bootstrap CI)\n\n"
        + md_table(["output", "source"] + NAMES, rows)
    )
    rows = []
    for s in SCALARS:
        a = sens["pce_analytic"][s]
        rows.append([s, "PCE (analytic)"] + [f"{a['S'][i]:.3f}/{a['ST'][i]:.3f}" for i in range(5)])
    T.append("### PCE analytic Sobol (S/ST)\n\n" + md_table(["output", "source"] + NAMES, rows))
    rows = []
    for s in SCALARS + ["dp_over_U2"]:
        r = sens["morris"][s]
        rows.append([s] + [f"{r.mu_star[i]:.3g}/{r.sigma[i]:.3g}" for i in range(5)])
    T.append(
        "### Morris mu*/sigma on the solver (unit coordinates)\n\n"
        + md_table(["output"] + NAMES, rows)
    )
    rows = [
        [f"{k}: {w}"] + [f"{v:.3f}" for v in sens[k][w]]
        for k in ("map", "map_norm")
        for w in ("S_agg", "ST_agg")
    ]
    T.append(
        "### Variance-weighted aggregate of the per-node Sobol maps of |u|\n\n"
        + md_table(["index"] + NAMES, rows)
    )
    # dimensional
    rows = [
        [
            f"{r['Re'][0]:.2f}",
            " / ".join(f"{u:.3f}" for u in r["U_max"]),
            " / ".join(f"{v:.5f}" for v in r["C_D"]),
            " / ".join(f"{v:.4g}" for v in r["dp"]),
            " / ".join(f"{v:.5f}" for v in r["dp_over_Ubar2"]),
        ]
        for r in dim["rows"]
    ]
    T.append(
        "### Dimensional analysis: triples of equal Re\n\n"
        + md_table(["Re", "U_max", "C_D", "dp", "dp/U_mean^2"], rows)
    )
    T.append(
        "max relative difference within triples: "
        + json.dumps({k: float(f"{v:.3g}") for k, v in dim["max_rel_diff"].items()})
        + "\n\nmax absolute: "
        + json.dumps({k: float(f"{v:.3g}") for k, v in dim["max_abs_diff"].items()})
        + "\n"
    )
    # calibration
    b = cal["bias2"]
    rows = [
        [
            n,
            f"{cal['y_true'][i]:.5g}",
            f"{cal['y_obs'][i]:.5g}",
            f"{cal['noise_sd'][i]:.3g}",
            f"{b['mean'][i]:.3g}",
            f"{np.sqrt(b['var'][i]):.3g}",
            f"{cal['level0_at_truth'][i] - cal['y_true'][i]:.3g}",
        ]
        for i, n in enumerate(cal["obs_names"])
    ]
    T.append(
        f"### Calibration data (truth at level 2; bias from {cal['n_pairs']} L0/L2 pairs)\n\n"
        + md_table(
            [
                "observable",
                "L2 truth",
                "noisy obs",
                "noise sd",
                "mean(L2-L0)",
                "sd(L2-L0)",
                "L0 - L2 at truth",
            ],
            rows,
        )
    )
    space = make_space()
    rows = []
    for vn, v in cal["variants"].items():
        sm = posterior_summary(v["smc"], space, cal["cols"])
        rows.append(
            [vn]
            + [f"{sm[n]['mean']:.4g} +- {sm[n]['sd']:.2g}" for n in CAL_NAMES]
            + [f"{sm['Re']['mean']:.2f} +- {sm['Re']['sd']:.2g}"]
        )
    truth_re = reynolds(np.array([[TRUTH[n] for n in NAMES]]))[0]
    T.append(
        "### Posterior mean +- sd (SMC, physical units); truth: "
        + ", ".join(f"{n}={TRUTH[n]}" for n in CAL_NAMES)
        + f", Re={truth_re:.2f}\n\n"
        + md_table(["variant"] + CAL_NAMES + ["Re"], rows)
    )
    v = cal["variants"]["all4"]
    am_s = posterior_summary(v["am"], space, cal["cols"])
    la = posterior_summary(
        np.random.default_rng(0)
        .multivariate_normal(v["laplace_mean"], v["laplace_cov"], 20000)
        .clip(0, 1),
        space,
        cal["cols"],
    )
    sm = posterior_summary(v["smc"], space, cal["cols"])
    rows = [
        [eng] + [f"{x[n]['mean']:.4g} +- {x[n]['sd']:.2g}" for n in CAL_NAMES]
        for eng, x in (("Laplace", la), ("adaptive Metropolis", am_s), ("SMC", sm))
    ]
    T.append("### Engines on the full data set\n\n" + md_table(["engine"] + CAL_NAMES, rows))
    rows = [[CAL_NAMES[j], f"{v['rhat'][j]:.3f}", f"{v['ess'][j]:.0f}"] for j in range(4)]
    T.append(
        f"AM diagnostics (4 chains x {v['am'].shape[1]} draws): acceptance "
        f"{np.round(v['am_acc'], 2).tolist()}\n\n"
        + md_table(["parameter", "split R-hat", "ESS"], rows)
    )
    # ablation of the likelihood terms on the main truth
    rows = []
    truth_u = np.array([TRUTH[n] for n in CAL_NAMES])
    for (frac, tag), samp in cal["ablation"].items():
        X = _phys(samp, space, cal["cols"])
        z = [(X[:, c].mean() - TRUTH[NAMES[c]]) / X[:, c].std(ddof=1) for c in cal["cols"]]
        sdrel = [X[:, c].std(ddof=1) / TRUTH[NAMES[c]] for c in cal["cols"]]
        rows.append(
            [f"{100 * frac:.2f} %", tag]
            + [f"{zz:+.2f}" for zz in z]
            + [f"{100 * v:.2f} %" for v in sdrel]
        )
    _ = truth_u
    T.append(
        "### Ablation on the main truth: (posterior mean - truth)/posterior sd, and relative "
        "posterior sd\n\n"
        + md_table(
            ["noise", "likelihood"]
            + [f"z({n})" for n in CAL_NAMES]
            + [f"sd/truth {n}" for n in CAL_NAMES],
            rows,
        )
    )
    # coverage
    rows = []
    for f in cov["noise_fracs"]:
        for tag in ("bias", "nobias", "bias_nosurvar"):
            c = cov[(f, tag)]["coverage"]
            for li, lev in enumerate(cov["levels"]):
                rows.append(
                    [f"{100 * f:.2f} %", tag, f"{lev:.2f}"]
                    + [f"{c[li, j]:.2f}" for j in range(4)]
                    + [f"{c[li].mean():.2f}"]
                )
    T.append(
        f"### Empirical coverage over {cov['n_truths']} level-1 truths\n\n"
        + md_table(["noise", "variant", "nominal"] + CAL_NAMES + ["mean"], rows)
    )
    b1 = cov["bias1"]
    T.append(
        "Level-0 to level-1 discrepancy used by the coverage study (mean / sd per observable "
        f"{cal['obs_names']}): {np.round(b1['mean'], 6).tolist()} / "
        f"{np.round(np.sqrt(b1['var']), 6).tolist()}\n"
    )
    return "\n".join(T)


def make_all(data, sur, sens, dim, cal, cov) -> None:
    make_figures(data, sur, sens, dim, cal, cov)
    txt = make_tables(data, sur, sens, dim, cal, cov)
    (RES / "tables.md").write_text(txt)
    # compact JSON of the main numbers (small, committed)
    save_json(
        "summary.json",
        {
            "scalar_test": {f"{k[0]}|{k[1]}": v for k, v in sur["scalar"]["test"].items()},
            "scalar_cv": {f"{k[0]}|{k[1]}": v for k, v in sur["scalar"]["cv"].items()},
            "field_test": {f: {k: v for k, v in sur["field"][f]["test"].items()} for f in FIELDS},
            "field_cv": {f: sur["field"][f]["cv"] for f in FIELDS},
            "dimensional": {
                "max_rel_diff": dim["max_rel_diff"],
                "max_abs_diff": dim["max_abs_diff"],
            },
            "coverage": {
                f"{f}|{t}": cov[(f, t)]["coverage"]
                for f in cov["noise_fracs"]
                for t in ("bias", "nobias", "bias_nosurvar")
            },
            "n_truths": cov["n_truths"],
        },
    )
    log(f"tables -> {RES / 'tables.md'}")


# ---------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", nargs="*", default=[])
    a = ap.parse_args(argv)
    force = set(a.force)
    workers = min(a.workers, 8)
    stage = a.stage
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    data = cached("data", lambda: stage_data(workers), force)
    if stage == "data":
        return
    sur = cached("surrogates", lambda: stage_surrogates(data), force)
    if stage == "surrogates":
        return
    sens = cached("sensitivity", lambda: stage_sensitivity(data, sur), force)
    dim = cached("dimensional", lambda: stage_dimensional(data), force)
    if stage in ("sensitivity", "dimensional"):
        return
    cal = cached("calibration", lambda: stage_calibration(data, sur), force)
    if stage == "calibration":
        return
    cov = cached("coverage", lambda: stage_coverage(data, sur, cal, min(workers, 6)), force)
    if stage == "coverage":
        return
    make_all(data, sur, sens, dim, cal, cov)


if __name__ == "__main__":
    main()
