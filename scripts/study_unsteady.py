"""End-to-end UQ study of the DFG cylinder in the periodic (von Karman shedding) regime (gate G4).

Single entry point; every stage is cached on disk and resumable:

* solver runs: ``uqkit.study.Study`` directories under ``runs/study_unsteady/<name>`` (git-ignored);
* stage results (pickles): ``runs/study_unsteady/stages/<name>.pkl`` (``--force <name>``);
* committed artefacts: figures in ``docs/figures/unsteady/``, small tables / JSON in
  ``docs/results/unsteady/``.

Usage::

    uv run python scripts/study_unsteady.py --stage conv|data_l0|data_l1|hazard|surrogates|
        sensitivity|calibration|coverage|tables|all [--workers 8] [--force NAME]

Stages: ``conv`` (convergence of the statistics: K = 4 vs 8 periods / tighter tolerances, long
runs), ``data_l0`` (level-0 training / test / Morris designs), ``data_l1`` (level-1 pairs and
synthetic truths), ``hazard`` (phase hazard: snapshot at a fixed time vs phase-independent fields),
``surrogates``, ``sensitivity``, ``calibration``, ``coverage``, ``tables``.

Parameter box (periodic regime; Re = (2/3) U_max D / nu with D = 0.1 the *reference* diameter):
Re ~ U(80, 140), inflow_asym ~ U(-0.2, 0.2), radius ~ U(0.04, 0.06), yc ~ U(0.18, 0.22); U_max is
set through the adapter's ``Re`` parameter at fixed nu = 1e-3. Dimensionless outputs depend on
(U_max, nu) only through Re (checked in the steady study), hence nu is not an independent input.
The lowest corner (Re = 80, r = 0.04, i.e. Re based on the actual diameter 64) sheds, see the
pilot / long-run checks in docs/STUDY_UNSTEADY.md.
References: Schaefer & Turek (1996) (DFG benchmark); Williamson (1996), Annu. Rev. Fluid Mech. 28
(shedding, Strouhal); Saltelli et al. (2010), Jansen (1999), Morris (1991), Sudret (2008),
Rasmussen & Williams (2006), Kennedy & O'Hagan (2001) (model discrepancy).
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

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "study_unsteady"
FIG = ROOT / "docs" / "figures" / "unsteady"
RES = ROOT / "docs" / "results" / "unsteady"

from uqkit import doe  # noqa: E402
from uqkit.calibration import (  # noqa: E402
    GaussianLikelihood,
    LogPosterior,
    adaptive_metropolis,
    effective_sample_size,
    empirical_coverage,
    ensemble_sampler,
    find_map,
    laplace_approximation,
    smc_sampler,
    split_rhat,
    uniform_prior,
)
from uqkit.reduction import WeightedPOD  # noqa: E402
from uqkit.sensitivity import morris_indices, sobol_from_saltelli  # noqa: E402
from uqkit.space import Parameter, ParameterSpace, Uniform  # noqa: E402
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

NAMES = ["Re", "inflow_asym", "radius", "yc"]
SCALARS = ["St", "C_D_mean", "C_D_amp", "C_L_amp", "dp_mean", "C_D_max", "C_L_max"]
FIELDS = ["u_x_mean", "u_y_mean", "p_mean", "u_rms", "v_h1_amp"]
N_TRAIN = 128  # training size: first 128 points of one 192-point Sobol sequence
N_TEST = 32  # test: points 128..159 of the same sequence (campaign stopped at 160 runs)
LC_SIZES = [16, 32, 64, 128]
N_MORRIS = 2  # solver Morris spot-check; full Morris runs on the surrogate
N_TRUTH = 12  # level-1 truths queued (the completed ones are used)
CAL_NAMES = ["Re", "radius", "inflow_asym"]  # calibrated parameters (yc known)
OBS = ["St", "C_D_mean", "C_L_amp", "dp_mean"]
NOISE_FRAC = 0.01  # observation noise sd = NOISE_FRAC * (prior sd of the observable)
NOISE_COVERAGE = (0.02, 0.005)
# production solver options (see the convergence stage): K measured periods, tolerances
EXTRA = {"K": 4, "tol_T": 1e-3, "tol_A": 1e-3}
EXTRA_TIGHT = {"K": 8, "tol_T": 1e-4, "tol_A": 1e-4}
CONV_POINTS = [  # (Re, inflow_asym, radius, yc): corners / centre of the box
    (80.0, -0.2, 0.04, 0.18),
    (80.0, 0.2, 0.06, 0.22),
    (140.0, 0.2, 0.04, 0.22),
    (140.0, -0.2, 0.06, 0.18),
    (110.0, 0.0, 0.05, 0.20),
    (80.0, 0.0, 0.04, 0.20),
]


# ---------------------------------------------------------------------------------------------
# problem definition
# ---------------------------------------------------------------------------------------------
def make_space() -> ParameterSpace:
    return ParameterSpace(
        [
            Parameter("Re", Uniform(80.0, 140.0), description="Reynolds number (mean velocity)"),
            Parameter("inflow_asym", Uniform(-0.2, 0.2), description="inflow asymmetry"),
            Parameter("radius", Uniform(0.04, 0.06), unit="m", description="cylinder radius"),
            Parameter("yc", Uniform(0.18, 0.22), unit="m", description="cylinder centre height"),
        ]
    )


def log(msg: str) -> None:
    print(f"[study_unsteady {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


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


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def save_json(name: str, obj: Any) -> None:
    RES.mkdir(parents=True, exist_ok=True)
    (RES / name).write_text(json.dumps(obj, indent=1, default=_json_default))


# ---------------------------------------------------------------------------------------------
# solver campaigns
# ---------------------------------------------------------------------------------------------
try:  # solver-side imports are only needed for the solver campaigns (not for synthetic tests)
    from ufe_uq import CylinderModel
except Exception:  # pragma: no cover
    CylinderModel = object  # type: ignore[assignment,misc]


@dataclass
class UCyl(CylinderModel):  # type: ignore[misc,valid-type]
    """Unsteady CylinderModel that drops the (large) per-step history from ``info``."""

    def __call__(self, params: dict[str, float]):
        res = super().__call__(params)
        res.info.pop("history", None)
        return res


def make_model(level: int, extra: dict | None = None, fields: tuple | None = None):
    from ufe.dfg.case import DFGConfig

    return UCyl(
        level=level,
        mode="unsteady",
        base=DFGConfig(extra=dict(EXTRA if extra is None else extra)),
        fields=fields,
    )


def run_level(
    level: int, space: ParameterSpace, X: np.ndarray, workers: int, name: str,
    extra: dict | None = None,
):  # fmt: skip
    from uqkit.study import Study

    model = make_model(level, extra)
    tag = json.dumps(EXTRA if extra is None else extra, sort_keys=True)
    st = Study(model, space, RUNS / name, model_id=f"cyl-unsteady-L{level}-{tag}")
    return st.run(X, n_workers=workers, progress=False)


def _long_run(args):
    """Direct long-time run (no periodicity detection) returning the force histories."""
    p, t_end = args
    from ufe.dfg.case import DFGConfig
    from ufe.dfg.unsteady import run_unsteady
    from ufe_uq.model import params_to_config

    base = DFGConfig(level=0, mode="unsteady", extra={"amp_min": 1e9, "steady_window": 1e9})
    cfg = params_to_config(dict(zip(NAMES, p, strict=True)), base).replace(t_end=t_end)
    r = run_unsteady(cfg)
    h = r.info["history"]
    return {"t": h["t"], "C_L": h["C_L"], "C_D": h["C_D"], "status": int(r.status), "p": p}


def stage_conv(workers: int) -> dict[str, Any]:
    """Convergence evidence: production vs tighter statistics (K = 8, tol 1e-4) + long runs."""
    from concurrent.futures import ProcessPoolExecutor

    space = make_space()
    X = np.array(CONV_POINTS)
    out: dict[str, Any] = {"X": X}
    t0 = time.perf_counter()
    out["prod"] = run_level(0, space, X, workers, "conv_prod", EXTRA)
    out["tight"] = run_level(0, space, X, workers, "conv_tight", EXTRA_TIGHT)
    log(f"  conv K=4 / K=8 done {time.perf_counter() - t0:.0f} s")
    import multiprocessing as mp

    with ProcessPoolExecutor(workers, mp_context=mp.get_context("forkserver")) as ex:
        out["long"] = list(ex.map(_long_run, [(tuple(p), 30.0) for p in X]))
    out["time"] = time.perf_counter() - t0
    return out


def stage_data_l0(workers: int) -> dict[str, Any]:
    """One Sobol sequence (192 points planned, campaign stopped after 160 by a scope decision):
    first 128 = training, points 128..159 = test (disjoint, space-filling)."""
    space = make_space()
    t0 = time.perf_counter()
    X_seq = doe.sobol_sequence(space, 192, seed=1)[: N_TRAIN + N_TEST]
    ds = run_level(0, space, X_seq, workers, "L0")
    idx = np.arange(len(X_seq))
    return {
        "train": ds.subset(idx < N_TRAIN),
        "test": ds.subset(idx >= N_TRAIN),
        "time": time.perf_counter() - t0,
    }


def stage_data_l1(workers: int) -> dict[str, Any]:
    """Collect the COMPLETED level-1 synthetic truths (12 LHS points were queued; the campaign
    was stopped by a scope decision, see STUDY_UNSTEADY.md). Nothing is launched here."""
    from uqkit.data import Dataset
    from uqkit.study import Study

    space = make_space()
    X_cov = doe.latin_hypercube(space, N_TRUTH, seed=7)
    model = make_model(1)
    tag = json.dumps(EXTRA, sort_keys=True)
    st = Study(model, space, RUNS / "L1", model_id=f"cyl-unsteady-L1-{tag}")
    done = np.array([st._exists(st.run_hash(p)) for p in space.as_dicts(X_cov)])
    ds = st.run(X_cov[done], n_workers=1, progress=False)  # all cached: nothing is run
    assert isinstance(ds, Dataset)
    return {"cov_X": X_cov[done], "cov_l1": ds, "n_queued": N_TRUTH, "done_mask": done}


def reynolds(X: np.ndarray) -> np.ndarray:
    return X[:, 0]


def stage_dim(workers: int) -> dict[str, Any]:
    """Dimensional check: same Re from (U_max, nu) = 0.7 x the baseline pair, i.e. other units."""
    space5 = ParameterSpace(
        [
            Parameter("U_max", Uniform(0.01, 5.0)),
            Parameter("nu", Uniform(1e-5, 1e-2)),
            Parameter("inflow_asym", Uniform(-0.2, 0.2)),
            Parameter("radius", Uniform(0.04, 0.06)),
            Parameter("yc", Uniform(0.18, 0.22)),
        ]
    )
    sp4 = make_space()
    X = doe.sobol_sequence(sp4, N_TRAIN + N_TEST, seed=1)[N_TRAIN : N_TRAIN + 4]  # test points
    f = 0.7
    nu0 = 1e-3
    Xd = np.column_stack(
        [1.5 * X[:, 0] * nu0 / 0.1 * f, np.full(len(X), nu0 * f), X[:, 1], X[:, 2], X[:, 3]]
    )
    from uqkit.study import Study

    st = Study(make_model(0), space5, RUNS / "dim", model_id="cyl-unsteady-dim")
    return {"X": X, "Xd": Xd, "f": f, "ds": st.run(Xd, n_workers=workers, progress=False)}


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


class LogGP:
    """GP on log y (positive outputs spanning a wide range); mean = exp(mu), sd by delta method."""

    def __init__(self, n_restarts: int = 3) -> None:
        self.gp = GaussianProcess(kernel="matern52", ard=True, noise=None, n_restarts=n_restarts)

    def fit(self, X, y):
        self.gp.fit(X, np.log(y))
        return self

    def predict(self, X, return_std: bool = False):
        mu, sd = self.gp.predict(X, return_std=True)
        m = np.exp(mu + 0.5 * sd**2)
        return (m, m * sd) if return_std else m


def make_factories(n_restarts: int = 3) -> dict[str, Any]:
    return {
        "GP": lambda: GaussianProcess(
            kernel="matern52", ard=True, noise=None, n_restarts=n_restarts
        ),
        "GP-log": lambda: LogGP(n_restarts),
        "PCE": lambda: UnitPCE(),
        "Quad": lambda: LinearRegression(quadratic=True),
        "Mean": lambda: MeanPredictor(),
    }


def scalar_scores(factory, Utr, ytr, Ute, yte) -> dict[str, float]:
    m = factory().fit(Utr, ytr)
    mu, sd = m.predict(Ute, return_std=True)
    return {
        "q2": float(q2(yte[:, None], mu[:, None])[0]),
        "rmse": float(rmse(yte[:, None], mu[:, None])[0]),
        "cov68": float(coverage(yte, mu, sd, 0.68)),
        "cov95": float(coverage(yte, mu, sd, 0.95)),
    }


def fit_scalar_models(Utr, Ytr, Ute, Yte, sizes, factories, cv_folds: int = 10) -> dict[str, Any]:
    """Learning curves (test set), CV and test scores at the largest size per model and output."""
    out: dict[str, Any] = {"lc": {}, "cv": {}, "test": {}}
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
        "trunc_q2": float(1.0 - fs.reducer_.reconstruction_error(Fte) / tot.sum()),
        "fs": fs,
    }


def field_cv(Utr, Ftr, W, n_modes, k=5, seed=0, n_restarts=1) -> dict[str, float]:
    """K-fold CV Q2 in the W norm."""
    n = len(Utr)
    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    mu = np.empty_like(Ftr)
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        mu[te] = field_surrogate(W, n_modes, n_restarts).fit(Utr[tr], Ftr[tr]).predict(Utr[te])
    err = wnorm2(Ftr - mu, W)
    tot = wnorm2(Ftr - Ftr.mean(axis=0), W)
    return {"q2_w": float(1.0 - err.sum() / tot.sum()), "rmse_w": float(np.sqrt(err.mean()))}


def field_weights(name: str):
    from ufe_uq import fields as F

    return F.field_weights(0, name)


def stage_surrogates(data: dict[str, Any]) -> dict[str, Any]:
    space = make_space()
    tr, te = data["train"], data["test"]
    ok_tr, ok_te = tr.ok_mask, te.ok_mask
    Utr = space.to_unit(tr.X)[ok_tr]
    Ute = space.to_unit(te.X)[ok_te]
    ntr = len(Utr)
    sizes = [n for n in LC_SIZES if n <= ntr]
    if sizes[-1] != ntr:
        sizes.append(ntr)
    res: dict[str, Any] = {"n_ok_train": ntr, "n_ok_test": int(ok_te.sum()), "sizes": sizes}
    Ytr = {s: tr.scalars[s][ok_tr] for s in SCALARS}
    Yte = {s: te.scalars[s][ok_te] for s in SCALARS}
    log("scalar surrogates: learning curves + CV")
    res["scalar"] = fit_scalar_models(Utr, Ytr, Ute, Yte, sizes, make_factories())
    res["field"] = {}
    for f in FIELDS:
        log(f"field surrogate {f}")
        W = field_weights(f)
        Ftr, Fte = tr.fields[f][ok_tr], te.fields[f][ok_te]
        pod = WeightedPOD(W=W).fit(Ftr)
        cum = pod.explained_energy_ratio_
        k7 = int(np.searchsorted(cum, 1 - 1e-6) + 1)
        n_modes = int(min(max(k7, 6), 30))  # 1e-6 energy residual, cap 30
        r: dict[str, Any] = {
            "cum_energy": cum[:60],
            "n_modes": n_modes,
            "k_99": int(np.searchsorted(cum, 0.99) + 1),
            "k_9999": int(np.searchsorted(cum, 0.9999) + 1),
        }
        lc = []
        for n in sizes:
            t0 = time.perf_counter()
            km = min(n_modes, n - 1)
            sc = field_scores(Utr[:n], Ftr[:n], Ute, Fte, W, km)
            sc.pop("fs")
            sc["n"], sc["modes"], sc["time"] = n, km, time.perf_counter() - t0
            lc.append(sc)
        r["lc"] = lc
        r["cv"] = field_cv(Utr, Ftr, W, n_modes)
        prod = field_scores(Utr, Ftr, Ute, Fte, W, n_modes)
        fs = prod.pop("fs")
        r["test"] = prod
        r["modes"] = fs.reducer_.modes_[:, :4].copy()
        r["mean"] = fs.reducer_.mean_.copy()
        mu = fs.predict(Ute)
        r["test_err_w"] = np.sqrt(
            wnorm2(Fte - mu, W) / np.maximum(wnorm2(Fte - Fte.mean(0), W).mean(), 1e-300)
        )
        res["field"][f] = r
    return res


# ---------------------------------------------------------------------------------------------
# phase hazard (SPEC 6.1)
# ---------------------------------------------------------------------------------------------
def stage_hazard_analysis(data: dict[str, Any], t_ref: float = 10.0) -> dict[str, Any]:
    """Phase hazard demonstrated from STORED data only (no extra runs).

    For each run the stored ``t_periodic`` is the time of a C_L peak and ``1 / T = f`` follows
    from the stored St (f = St Re nu / D^2). The shedding phase at the common time ``t_ref``
    (periodic state extrapolated back, which is how an instantaneous snapshot at a fixed time
    would see it) is phi = ((t_ref - t_periodic) / T) mod 1. Reconstructed instantaneous
    quantities (first-harmonic model, uniform spatial phase): C_L(t_ref) = C_L_amp cos 2 pi phi and
    the fluctuating field v'(x, t_ref) = v_h1_amp(x) cos 2 pi phi."""
    space = make_space()
    tr, te = data["train"], data["test"]
    out: dict[str, Any] = {"t_ref": t_ref}

    def phase(ds):
        ok = ds.ok_mask
        Re = ds.X[ok, 0]
        T = 1.0 / (ds.scalars["St"][ok] * Re * 1e-3 / 0.1**2)
        return ((t_ref - ds.scalars["t_periodic"][ok]) / T) % 1.0, T

    ph_tr, T_tr = phase(tr)
    ph_te, _ = phase(te)
    Utr, Ute = space.to_unit(tr.X)[tr.ok_mask], space.to_unit(te.X)[te.ok_mask]
    amp_tr, amp_te = tr.scalars["C_L_amp"][tr.ok_mask], te.scalars["C_L_amp"][te.ok_mask]
    inst_tr, inst_te = amp_tr * np.cos(2 * np.pi * ph_tr), amp_te * np.cos(2 * np.pi * ph_te)
    fac = lambda: GaussianProcess(noise=None, n_restarts=3)  # noqa: E731
    out["scalars"] = {
        "C_L_amp (phase independent)": scalar_scores(fac, Utr, amp_tr, Ute, amp_te),
        f"C_L(t={t_ref:g}) (instantaneous, reconstructed)": scalar_scores(
            fac, Utr, inst_tr, Ute, inst_te
        ),
    }
    W = field_weights("v_h1_amp")
    Ftr, Fte = tr.fields["v_h1_amp"][tr.ok_mask], te.fields["v_h1_amp"][te.ok_mask]
    n_modes = 8
    out["fields"] = {
        "v_h1_amp (phase independent)": field_scores(Utr, Ftr, Ute, Fte, W, n_modes)["q2_w"],
        f"v'(x, t={t_ref:g}) = v_h1_amp cos(2 pi phi)": field_scores(
            Utr,
            Ftr * np.cos(2 * np.pi * ph_tr)[:, None],
            Ute,
            Fte * np.cos(2 * np.pi * ph_te)[:, None],
            W,
            n_modes,
        )["q2_w"],
    }
    # nearest-neighbour phase differences: close parameters, unrelated phases
    from scipy.spatial.distance import cdist

    D = cdist(Utr, Utr)
    iu = np.triu_indices(len(Utr), 1)
    dist = D[iu]
    dphi = np.abs(ph_tr[:, None] - ph_tr[None, :])[iu]
    dphi = np.minimum(dphi, 1.0 - dphi)
    near = dist < 0.3
    out.update(
        phase=ph_tr, Re=tr.X[tr.ok_mask, 0], dist=dist, dphi=dphi, n_near=int(near.sum()),
        mean_dphi_near=float(dphi[near].mean()), mean_dphi_all=float(dphi.mean()),
        frac_near_within_0p05=float((dphi[near] < 0.05).mean()),
        cycles_to_t_ref_range=float(np.ptp((t_ref - tr.scalars["t_periodic"][tr.ok_mask]) / T_tr)),
    )  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------
# sensitivity
# ---------------------------------------------------------------------------------------------
def saltelli_unit(n: int, d: int, seed: int):
    from scipy.stats import qmc

    S = qmc.Sobol(2 * d, scramble=True, seed=seed).random_base2(int(np.log2(n)))
    UA, UB = S[:, :d], S[:, d:]
    UAB = np.repeat(UA[None], d, axis=0)
    for i in range(d):
        UAB[i][:, i] = UB[:, i]
    return UA, UB, UAB


def sobol_on_surrogate(predict, d: int, n: int = 2**13, seed: int = 0, n_boot: int = 200):
    UA, UB, UAB = saltelli_unit(n, d, seed)
    y = np.asarray(predict(np.vstack([UA, UB, *UAB])))
    yA, yB = y[:n], y[n : 2 * n]
    yAB = y[2 * n :].reshape((d, n) + y.shape[1:])
    return sobol_from_saltelli(yA, yB, yAB, n_boot=n_boot, seed=seed)


def sobol_map(F, W, Utr, d: int, coords, n_map: int = 256, n_modes: int = 12) -> dict[str, Any]:
    """Per-node first / total Sobol indices of a field from a POD + GP surrogate."""
    fs = field_surrogate(W, n_modes, n_restarts=2).fit(Utr, F)
    UA, UB, UAB = saltelli_unit(n_map, d, 21)
    Fp = fs.predict(np.vstack([UA, UB, *UAB]))
    yA, yB, yAB = Fp[:n_map], Fp[n_map : 2 * n_map], Fp[2 * n_map :].reshape(d, n_map, -1)
    res = sobol_from_saltelli(yA, yB, yAB, n_boot=10, seed=0)
    S0, ST0 = np.nan_to_num(res.S), np.nan_to_num(res.ST)
    out = {"S": S0, "ST": ST0, "var": res.var, "coords": coords}
    wv = np.asarray(W.diagonal()) * res.var
    out["S_agg"] = (S0 * wv).sum(axis=1) / wv.sum()
    out["ST_agg"] = (ST0 * wv).sum(axis=1) / wv.sum()
    return out


def stage_sensitivity(data: dict[str, Any]) -> dict[str, Any]:
    from ufe_uq import fields as F_

    space = make_space()
    d = space.dim
    tr = data["train"]
    ok = tr.ok_mask
    Utr = space.to_unit(tr.X)[ok]
    out: dict[str, Any] = {}
    gps = {
        s: GaussianProcess(noise=None, n_restarts=3).fit(Utr, tr.scalars[s][ok]) for s in SCALARS
    }
    pce = {s: UnitPCE().fit(Utr, tr.scalars[s][ok]) for s in SCALARS}
    out["surrogate"], out["pce_analytic"] = {}, {}
    for s in SCALARS:
        out["surrogate"][s] = sobol_on_surrogate(gps[s].predict, d, 2**13, seed=10)
        si = pce[s].pce.sobol_indices()
        out["pce_analytic"][s] = (
            {"S": si.first, "ST": si.total} if hasattr(si, "first") else {"S": si[0], "ST": si[1]}
        )
    # Morris: large r on the GP surrogate (unit coordinates) + solver spot-check (r = 2)
    mu_d = doe.morris_design(space, r=300, levels=4, seed=5)
    r = mu_d.U.shape[0]
    out["morris"] = {}
    for s in SCALARS:
        Y = gps[s].predict(mu_d.U.reshape(-1, d)).reshape(r, d + 1)
        out["morris"][s] = morris_indices(mu_d.U, Y, seed=0)
    # per-node Sobol maps (FE-mass weighted POD + GP) of the phase-independent fields
    out["map"] = {}
    for f in ("u_rms",):
        log(f"per-node Sobol map {f}")
        W = F_.field_weights(0, f)
        out["map"][f] = sobol_map(
            tr.fields[f][ok], W, Utr, d, F_.node_coordinates(0, f), n_modes=12
        )
    return out


def stage_dimensional(data: dict[str, Any], dim: dict[str, Any]) -> dict[str, Any]:
    """Dimensionless outputs at equal Re but 0.7 x (U_max, nu): St, C_D_mean, C_L_amp, dp / U2."""
    te = data["test"]
    X = dim["X"]
    base_idx = np.arange(len(X))
    ds = dim["ds"]
    out: dict[str, Any] = {"rows": []}
    Ubase = 1.5 * X[:, 0] * 1e-3 / 0.1
    Ualt = dim["f"] * Ubase
    for i in base_idx:
        if not (te.ok_mask[i] and ds.ok_mask[i]):
            continue
        row = {"Re": float(X[i, 0])}
        for s in ("St", "C_D_mean", "C_D_amp", "C_L_amp"):
            row[s] = (float(te.scalars[s][i]), float(ds.scalars[s][i]))
        row["dp_over_U2"] = (
            float(te.scalars["dp_mean"][i] / (2 / 3 * Ubase[i]) ** 2),
            float(ds.scalars["dp_mean"][i] / (2 / 3 * Ualt[i]) ** 2),
        )
        out["rows"].append(row)
    keys = ("St", "C_D_mean", "C_D_amp", "C_L_amp", "dp_over_U2")
    out["max_rel_diff"] = {
        k: float(max(abs(r[k][0] - r[k][1]) / abs(r[k][0]) for r in out["rows"])) for k in keys
    }
    return out


# ---------------------------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------------------------
def discretisation_bias(y_fine: np.ndarray, y_coarse: np.ndarray) -> dict[str, np.ndarray]:
    dlt = y_fine - y_coarse
    return {"mean": dlt.mean(axis=0), "var": dlt.var(axis=0, ddof=1), "delta": dlt}


class ObsPredictor:
    """Batched predictor theta_unit (n, k) -> (mean, var) of the selected observables."""

    def __init__(self, gp, cols, u_fixed, sel, bias=None, bias_var=None, use_sur_var=True):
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


def build_posterior(pred, y_obs, noise_sd, k):
    like = GaussianLikelihood(y_obs, noise_sd**2, pred, batched=True)
    return LogPosterior(
        like, uniform_prior(np.zeros(k), np.ones(k)), bounds=(np.zeros(k), np.ones(k))
    )


def posterior_summary(samples_unit: np.ndarray, space: ParameterSpace, cols: list[int]) -> dict:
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
    return out


def run_engines(post, k, seed=0, n_draws=3000, n_burn=2000, n_chains=4, n_smc=2000, do_am=True):
    out: dict[str, Any] = {}
    lap = laplace_approximation(post, (np.zeros(k), np.ones(k)), n_starts=8, seed=seed)
    out["laplace"] = lap
    if do_am:
        rng = np.random.default_rng(seed + 1)
        x0 = []
        while len(x0) < n_chains:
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


def obs_matrix(ds, names=OBS, mask=None) -> np.ndarray:
    m = ds.ok_mask if mask is None else mask
    return np.column_stack([ds.scalars[s][m] for s in names])


def surrogate_bias(gp, Utruth: np.ndarray, Y1: np.ndarray, exclude: int | None = None):
    """Discretisation bias (level 1 - level 0) estimated WITHOUT level-0 pairs: the GP trained on
    level-0 runs predicts level 0 at each completed level-1 truth (surrogate error << bias).
    ``exclude`` drops one truth (leave-one-out)."""
    keep = np.arange(len(Y1)) != (-1 if exclude is None else exclude)
    delta = Y1[keep] - gp.predict(Utruth[keep])
    return {"mean": delta.mean(axis=0), "var": delta.var(axis=0, ddof=1), "delta": delta}


def stage_calibration(data: dict[str, Any], l1: dict[str, Any]) -> dict[str, Any]:
    space = make_space()
    tr = data["train"]
    ok = tr.ok_mask
    Utr = space.to_unit(tr.X)[ok]
    Y = obs_matrix(tr, OBS, ok)
    log("calibration: multi-output GP on observables")
    gp = GaussianProcess(noise=None, n_restarts=3).fit(Utr, Y)
    cv = l1["cov_l1"]
    okc = cv.ok_mask
    Xc = cv.X[okc]
    Uc = space.to_unit(Xc)
    Y1 = obs_matrix(cv, OBS, okc)
    # main truth: the completed level-1 run closest to the centre of the box (unit coordinates)
    jm = int(np.argmin(np.linalg.norm(Uc - 0.5, axis=1)))
    truth = dict(zip(NAMES, Xc[jm], strict=True))
    cols = [NAMES.index(n) for n in CAL_NAMES]
    u_fixed = Uc[jm].copy()
    prior_sd = Y.std(axis=0, ddof=1)
    noise_sd = NOISE_FRAC * prior_sd
    bias1 = surrogate_bias(gp, Uc, Y1, exclude=jm)
    y_true = Y1[jm]
    rng = np.random.default_rng(123)
    y_obs = y_true + noise_sd * rng.standard_normal(len(OBS))
    out: dict[str, Any] = {
        "obs_names": OBS, "y_true": y_true, "y_obs": y_obs, "noise_sd": noise_sd,
        "bias1": bias1, "prior_sd": prior_sd, "truth_unit": u_fixed[cols], "truth": truth,
        "level0_at_truth": gp.predict(u_fixed[None])[0], "n_pairs": int(len(Y1) - 1),
        "gp_lengthscales": gp.lengthscales_, "main_truth_index": jm,
    }  # fmt: skip
    variants = {
        "St": [0],
        "St+C_D": [0, 1],
        "St+C_D+C_L_amp": [0, 1, 2],
        "all4": [0, 1, 2, 3],
    }
    out["variants"] = {}
    for vname, sel in variants.items():
        log(f"calibration variant {vname}")
        pred = ObsPredictor(gp, cols, u_fixed, sel, bias1["mean"], bias1["var"])
        post = build_posterior(pred, y_obs[sel], noise_sd[sel], len(cols))
        eng = run_engines(post, len(cols), seed=7, do_am=(vname == "all4"), n_smc=2000)
        v: dict[str, Any] = {
            "sel": sel, "smc": eng["smc"].particles, "smc_logZ": eng["smc"].log_evidence,
            "laplace_mean": eng["laplace"].mean, "laplace_cov": eng["laplace"].cov,
        }  # fmt: skip
        if "am" in eng:
            v.update(
                am=eng["am"].samples, am_acc=eng["am"].acceptance,
                rhat=eng["am_rhat"], ess=eng["am_ess"],
            )  # fmt: skip
        out["variants"][vname] = v
    out["ablation"] = {}
    sel = variants["all4"]
    for tag, kw in (
        ("full", {}),
        ("nobias", {"bias": None, "bias_var": None}),
        ("nosurvar", {"use_sur_var": False}),
    ):
        pred = ObsPredictor(
            gp, cols, u_fixed, sel,
            kw["bias"] if "bias" in kw else bias1["mean"],
            kw["bias_var"] if "bias_var" in kw else bias1["var"],
            use_sur_var=kw.get("use_sur_var", True),
        )  # fmt: skip
        post = build_posterior(pred, y_obs[sel], noise_sd[sel], len(cols))
        out["ablation"][tag] = run_engines(post, len(cols), seed=7, do_am=False)["smc"].particles
    out["cols"], out["gp"] = cols, gp
    return out


def stage_coverage(data: dict[str, Any], l1: dict[str, Any], cal: dict[str, Any]) -> dict[str, Any]:
    """Coverage of 50/80/95 % intervals over the level-1 synthetic truths."""
    space = make_space()
    gp, cols = cal["gp"], cal["cols"]
    sel = list(range(len(OBS)))
    cv = l1["cov_l1"]
    okc = cv.ok_mask
    Xc = cv.X[okc]
    Yc = obs_matrix(cv, OBS, okc)
    prior_sd = cal["prior_sd"]
    levels = (0.5, 0.8, 0.95)
    res: dict[str, Any] = {
        "n_truths": int(okc.sum()), "levels": levels, "noise_fracs": NOISE_COVERAGE,
    }  # fmt: skip
    k = len(cols)
    Utruth = space.to_unit(Xc)
    for frac in NOISE_COVERAGE:
        noise_sd = frac * prior_sd
        for tag, use_bias, use_var in (
            ("bias", True, True),
            ("nobias", False, True),
            ("bias_nosurvar", True, False),
        ):
            samples = []
            for j in range(len(Xc)):
                bias1 = surrogate_bias(gp, Utruth, Yc, exclude=j)  # leave-one-out bias
                pred = ObsPredictor(
                    gp, cols, Utruth[j].copy(), sel,
                    bias1["mean"] if use_bias else None,
                    bias1["var"] if use_bias else None,
                    use_sur_var=use_var,
                )  # fmt: skip
                rng = np.random.default_rng(1000 + j)
                y_obs = Yc[j] + noise_sd * rng.standard_normal(len(OBS))
                post = build_posterior(pred, y_obs, noise_sd, k)
                xm, _ = find_map(post, (np.zeros(k), np.ones(k)), n_starts=6, seed=j)
                w0 = np.clip(xm + 0.02 * rng.standard_normal((32, k)), 1e-6, 1 - 1e-6)
                w0 = np.where(np.isfinite(post.batch(w0))[:, None], w0, xm)
                ch = ensemble_sampler(
                    post.batch, w0, n_draws=400, n_burn=600, thin=2, vectorized=True, seed=j
                )
                samples.append(ch.samples.reshape(-1, k))
            cov = empirical_coverage(Utruth[:, cols], samples, levels)
            res[(frac, tag)] = {
                "coverage": cov, "samples_sd": np.array([s_.std(axis=0) for s_ in samples]),
            }  # fmt: skip
            log(f"coverage noise {frac} {tag}: {np.round(cov.mean(axis=1), 2).tolist()}")
    res["truths_unit"] = Utruth[:, cols]
    return res


# ---------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"figure.dpi": 110, "savefig.dpi": 110, "font.size": 9, "axes.grid": True,
         "grid.alpha": 0.3}
    )  # fmt: skip
    return plt


COL = {"GP": "C0", "GP-log": "C3", "PCE": "C1", "Quad": "C2", "Mean": "C7"}
PLAB = {"Re": "Re", "inflow_asym": r"$\alpha$", "radius": "$r$", "yc": r"$y_c$"}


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
    ax.set_xlim(0, 1.2), ax.set_ylim(0, 0.41), ax.grid(False)
    return h


def fig_conv(conv, plt):
    from ufe.dfg import periodic  # noqa: F401

    fig, ax = plt.subplots(2, 3, figsize=(15, 6.5))
    for i, r in enumerate(conv["long"]):
        a = ax.flat[i]
        t, cl = r["t"], r["C_L"]
        a.plot(t, cl, lw=0.6)
        tp = conv["prod"].scalars["t_periodic"][i]
        a.axvline(tp, color="r", ls="--", lw=0.8, label="periodic state detected")
        p = r["p"]
        a.set_title(f"Re={p[0]:.0f} a={p[1]:+.1f} r={p[2]:.2f} yc={p[3]:.2f}", fontsize=8)
        a.set_xlabel("t"), a.set_ylabel("C_L")
    ax.flat[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "convergence_long_runs.png")
    plt.close(fig)


def long_run_check(conv) -> list[dict[str, float]]:
    """Amplitude / frequency of C_L over the last 8 time units of the 30-unit runs vs production."""
    rows = []
    for r in conv["long"]:
        t, cl, cd = r["t"], r["C_L"], r["C_D"]
        pk = [j for j in range(1, len(cl) - 1) if cl[j] > cl[j - 1] and cl[j] >= cl[j + 1]]
        pk = np.array([j for j in pk if t[j] > 22.0])
        tp = t[pk]
        T = float(np.diff(tp).mean()) if len(pk) > 2 else float("nan")
        amp = float(cl[pk].mean())
        sl = t > 22.0
        p = r["p"]
        Ubar = (1.0 / 3.0) * 2 * 1.5 * p[0] * 1e-3 / 0.1 * 1.0  # = Re nu / D
        St_long = 0.1 / T * (1.0 / (p[0] * 1e-3 / 0.1)) if T == T else float("nan")
        rows.append(
            {"Re": p[0], "St_long": St_long, "C_L_peak_long": amp,
             "C_D_mean_long": float(cd[sl].mean()), "Ubar": Ubar}
        )  # fmt: skip
    return rows


def fig_fields(data, plt):
    """Mean, rms and first-harmonic fields for the lowest-/centre-/highest-Re test samples."""
    te = data["test"]
    ok = np.where(te.ok_mask)[0]
    order = ok[np.argsort(te.X[ok, 0])]
    pick = [order[0], order[len(order) // 2], order[-1]]
    m, tri = _tri()
    nv = m.points.shape[0]
    fig, ax = plt.subplots(3, 3, figsize=(15, 7.5))
    for c, i in enumerate(pick):
        for r, (f, cm, sym) in enumerate(
            (
                ("u_x_mean", "RdBu_r", False),
                ("u_rms", "viridis", False),
                ("v_h1_amp", "viridis", False),
            )
        ):
            h = tricontour(
                ax[r, c], tri, te.fields[f][i], nv, cmap="RdBu_r" if sym else cm, sym=sym,
                title=f"{f}  Re={te.X[i, 0]:.0f} r={te.X[i, 2]:.3f} a={te.X[i, 1]:+.2f}",
            )  # fmt: skip
            fig.colorbar(h, ax=ax[r, c], fraction=0.03)
    fig.tight_layout()
    fig.savefig(FIG / "fields_mean_rms_harmonic.png")
    plt.close(fig)


def fig_design(data, plt):
    tr, te = data["train"], data["test"]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    for ds, lab, c in ((tr, "train", "C0"), (te, "test", "C1")):
        ok = ds.ok_mask
        ax[0].plot(ds.X[ok, 0], ds.X[ok, 2], ".", color=c, ms=4, label=lab)
        ax[0].plot(ds.X[~ok, 0], ds.X[~ok, 2], "rx", ms=6)
    ax[0].set_xlabel("Re"), ax[0].set_ylabel("radius"), ax[0].legend()
    wt = [d_.info["wall_time"] for d_ in ()]  # placeholder (wall times come via tables)
    _ = wt
    ok = tr.ok_mask
    sc = ax[1].scatter(tr.X[ok, 0], tr.scalars["t_periodic"][ok], c=tr.X[ok, 2], s=8)
    ax[1].set_xlabel("Re"), ax[1].set_ylabel("t when periodic state detected")
    fig.colorbar(sc, ax=ax[1], label="radius")
    ax[2].scatter(tr.X[ok, 0], tr.scalars["St"][ok], c=tr.X[ok, 2], s=8)
    ax[2].set_xlabel("Re"), ax[2].set_ylabel("St")
    sc = ax[3].scatter(tr.X[ok, 0], tr.scalars["C_L_amp"][ok], c=tr.X[ok, 2], s=8)
    ax[3].set_xlabel("Re"), ax[3].set_ylabel("C_L_amp")
    fig.tight_layout()
    fig.savefig(FIG / "design_and_outputs.png")
    plt.close(fig)


def fig_hazard(hza, plt):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].scatter(hza["Re"], hza["phase"], s=8)
    ax[0].set_xlabel("Re"), ax[0].set_ylabel(f"phase at t={hza['t_ref']:g} (cycles mod 1)")
    ax[0].set_title(f"{hza['cycles_to_t_ref_range']:.1f} cycles of spread over the box")
    ax[1].plot(hza["dist"], hza["dphi"], ".", ms=1.5, alpha=0.4)
    ax[1].axhline(0.25, color="k", ls="--", lw=0.8, label="unrelated phases (mean 0.25)")
    ax[1].set_xlabel("distance in unit coordinates"), ax[1].set_ylabel("|phase difference|")
    ax[1].set_title("close parameters, unrelated phases"), ax[1].legend(fontsize=7)
    names = list(hza["scalars"]) + list(hza["fields"])
    q = [v["q2"] for v in hza["scalars"].values()] + list(hza["fields"].values())
    ax[2].bar(range(len(names)), [max(x, -1) for x in q], color=["C0", "C3", "C0", "C3"])
    ax[2].set_xticks(range(len(names)), [n.split("(")[0] for n in names], rotation=30, ha="right")
    (
        ax[2].set_ylabel("test Q2 (GP / POD+GP)"),
        ax[2].set_title("phase-independent (blue) vs instantaneous (red)"),
    )
    fig.tight_layout()
    fig.savefig(FIG / "phase_hazard.png")
    plt.close(fig)


def fig_parity(data, plt):
    space = make_space()
    tr, te = data["train"], data["test"]
    Utr = space.to_unit(tr.X)[tr.ok_mask]
    Ute = space.to_unit(te.X)[te.ok_mask]
    fig, ax = plt.subplots(2, len(SCALARS), figsize=(3.1 * len(SCALARS), 6.2))
    fac = make_factories()
    for j, s in enumerate(SCALARS):
        ytr, yte = tr.scalars[s][tr.ok_mask], te.scalars[s][te.ok_mask]
        for r, nm in enumerate(("GP", "PCE")):
            m = fac[nm]().fit(Utr, ytr)
            mu, sd = m.predict(Ute, return_std=True)
            a = ax[r, j]
            a.errorbar(yte, mu, yerr=1.96 * sd, fmt=".", ms=3, alpha=0.5, elinewidth=0.5,
                       color=COL[nm])  # fmt: skip
            lo, hi = yte.min(), yte.max()
            a.plot([lo, hi], [lo, hi], "k-", lw=0.8)
            a.set_title(f"{nm}: {s}\nQ2={q2(yte[:, None], mu[:, None])[0]:.4f}", fontsize=8)
            a.set_xlabel("solver"), a.set_ylabel("surrogate")
    fig.tight_layout()
    fig.savefig(FIG / "parity_scalars.png")
    plt.close(fig)


def fig_learning(sur, plt):
    fig, ax = plt.subplots(1, len(SCALARS), figsize=(3.2 * len(SCALARS), 3.6))
    for j, s in enumerate(SCALARS):
        for nm in ("GP", "GP-log", "PCE", "Quad", "Mean"):
            lc = sur["scalar"]["lc"][(nm, s)]
            ax[j].loglog([c["n"] for c in lc], [max(1 - c["q2"], 1e-9) for c in lc], "o-",
                         color=COL[nm], label=nm, ms=3)  # fmt: skip
        ax[j].set_title(s), ax[j].set_xlabel("training runs n"), ax[j].set_ylabel("1 - Q2 (test)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "learning_curves_scalars.png")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for f in FIELDS:
        lc = sur["field"][f]["lc"]
        ax[0].loglog([c["n"] for c in lc], [max(1 - c["q2_w"], 1e-9) for c in lc], "o-", label=f)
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


def fig_modes(sur, plt):
    m, tri = _tri()
    nv = m.points.shape[0]
    fields = ["u_x_mean", "p_mean", "u_rms", "v_h1_amp"]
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
    fig, ax = plt.subplots(2, len(SCALARS), figsize=(3.1 * len(SCALARS), 6.2), sharey="row")
    x = np.arange(len(NAMES))
    for j, s in enumerate(SCALARS):
        for r, which in enumerate(("S", "ST")):
            a = ax[r, j]
            g = sens["surrogate"][s]
            a.bar(x - 0.2, getattr(g, which), 0.4, yerr=_ci_err(g, which), capsize=2,
                  label="GP surrogate", color="C0")  # fmt: skip
            pa = sens["pce_analytic"][s]
            a.bar(x + 0.2, pa[which], 0.4, label="PCE (analytic)", color="C1")
            a.set_xticks(x, [PLAB[n] for n in NAMES])
            a.set_title(f"{which}: {s}")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "sobol_bars.png")
    plt.close(fig)


def _morris_err(r):
    return np.vstack(
        [np.maximum(r.mu_star - r.mu_star_conf[0], 0), np.maximum(r.mu_star_conf[1] - r.mu_star, 0)]
    )


def fig_morris(sens, plt):
    keys = [s for s in SCALARS if s in sens["morris"]]
    fig, ax = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.4))
    for j, s in enumerate(keys):
        r = sens["morris"][s]
        ax[j].errorbar(r.mu_star, r.sigma, xerr=_morris_err(r), fmt="o")
        for i, n in enumerate(NAMES):
            ax[j].annotate(n, (r.mu_star[i], r.sigma[i]), textcoords="offset points",
                           xytext=(4, 4), fontsize=7)  # fmt: skip
        ax[j].set_xlabel("mu* (unit coordinates)"), ax[j].set_ylabel("sigma"), ax[j].set_title(s)
    fig.tight_layout()
    fig.savefig(FIG / "morris.png")
    plt.close(fig)


def fig_sobol_map(sens, plt):
    m, tri = _tri()
    nv = m.points.shape[0]
    for f, fname in (("u_rms", "sobol_map_u_rms.png"),):
        mp = sens["map"][f]
        fig, ax = plt.subplots(2, 3, figsize=(15, 6))
        for i, n in enumerate(NAMES):
            h = tricontour(ax.flat[i], tri, np.clip(mp["S"][i], 0, 1), nv, cmap="viridis",
                           sym=False, title=f"first-order Sobol of {f}: {n}")  # fmt: skip
            h.set_clim(0, 1)
            fig.colorbar(h, ax=ax.flat[i], fraction=0.03)
        h = tricontour(ax.flat[4], tri, np.log10(np.maximum(mp["var"][:nv], 1e-14)), nv,
                       cmap="magma", sym=False, title=f"log10 Var[{f}]")  # fmt: skip
        fig.colorbar(h, ax=ax.flat[4], fraction=0.03)
        ax.flat[5].axis("off")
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
    truth = np.array([cal["truth"][n] for n in NAMES])
    cases = [("St", "grey"), ("St+C_D", "C0"), ("St+C_D+C_L_amp", "C2"), ("all4", "C3")]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for name, c in cases:
        X = _phys(cal["variants"][name]["smc"], space, cols)
        ax[0, 0].hist(X[:, 0], bins=50, density=True, histtype="step", color=c, label=name)
        ax[0, 1].hist(X[:, 2], bins=40, density=True, histtype="step", color=c, label=name)
        ax[0, 2].hist(X[:, 1], bins=40, density=True, histtype="step", color=c, label=name)
        ax[1, 0].plot(X[::4, 0], X[::4, 2], ".", ms=2, color=c, alpha=0.4)
        ax[1, 1].plot(X[::4, 0], X[::4, 1], ".", ms=2, color=c, alpha=0.4)
        ax[1, 2].plot(X[::4, 2], X[::4, 1], ".", ms=2, color=c, alpha=0.4)
    ax[0, 0].axvline(truth[0], color="k"), ax[0, 0].set_xlabel("Re"), ax[0, 0].legend()
    ax[0, 1].axvline(truth[2], color="k"), ax[0, 1].set_xlabel("radius [m]")
    ax[0, 2].axvline(truth[1], color="k"), ax[0, 2].set_xlabel("inflow_asym")
    ax[1, 0].plot(truth[0], truth[2], "k*", ms=12), ax[1, 0].set_xlabel("Re")
    ax[1, 0].set_ylabel("radius")
    ax[1, 1].plot(truth[0], truth[1], "k*", ms=12), ax[1, 1].set_xlabel("Re")
    ax[1, 1].set_ylabel("inflow_asym")
    ax[1, 2].plot(truth[2], truth[1], "k*", ms=12), ax[1, 2].set_xlabel("radius")
    ax[1, 2].set_ylabel("inflow_asym")
    fig.tight_layout()
    fig.savefig(FIG / "posteriors_identifiability.png")
    plt.close(fig)
    v = cal["variants"]
    fig, ax = plt.subplots(1, len(cols), figsize=(4 * len(cols), 3.6))
    for j, c in enumerate(cols):
        for lab, samp, col in (
            ("AM", v["all4"]["am"], "C0"),
            ("SMC", v["all4"]["smc"], "C1"),
            ("SMC no bias term", cal["ablation"]["nobias"], "C3"),
            ("SMC no surrogate var", cal["ablation"]["nosurvar"], "C4"),
        ):
            X = _phys(samp, space, cols)[:, c]
            ax[j].hist(X, bins=50, density=True, histtype="step", color=col, label=lab)
        mu = v["all4"]["laplace_mean"]
        sd = np.sqrt(np.diag(v["all4"]["laplace_cov"]))
        Xl = _phys(np.vstack([mu - 2 * sd, mu, mu + 2 * sd]), space, cols)[:, c]
        ax[j].axvline(truth[c], color="k"), ax[j].set_xlabel(NAMES[c])
        ax[j].plot(Xl, [0, 0, 0], "k|", ms=12)
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "posterior_engines.png")
    plt.close(fig)
    am = v["all4"]["am"]
    fig, ax = plt.subplots(1, am.shape[2], figsize=(4 * am.shape[2], 2.8))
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
        a.set_ylabel(f"empirical coverage ({cov['n_truths']} truths x {len(CAL_NAMES)} params)")
        a.set_title(f"noise sd = {100 * f:.2f} % of prior sd")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "coverage.png")
    plt.close(fig)


def fig_bias(cal, plt):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    x = np.arange(len(cal["obs_names"]))
    b = cal["bias1"]
    ax.bar(x - 0.27, np.abs(b["mean"]) / cal["noise_sd"], 0.27, label="|mean(L1 - L0)| / noise sd")
    ax.bar(x, np.sqrt(b["var"]) / cal["noise_sd"], 0.27, label="sd(L1 - L0) / noise sd")
    ax.bar(x + 0.27, np.ones_like(x, float), 0.27, label="noise sd", color="grey")
    ax.set_xticks(x, cal["obs_names"]), ax.set_yscale("log"), ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "discretisation_bias.png")
    plt.close(fig)


def make_figures(**d) -> None:
    plt = _plt()
    FIG.mkdir(parents=True, exist_ok=True)
    if "conv" in d:
        fig_conv(d["conv"], plt)
    if "data" in d:
        fig_fields(d["data"], plt)
        fig_design(d["data"], plt)
        fig_parity(d["data"], plt)
    if "hza" in d:
        fig_hazard(d["hza"], plt)
    if "sur" in d:
        fig_learning(d["sur"], plt)
        fig_pod(d["sur"], plt)
        fig_modes(d["sur"], plt)
    if "sens" in d:
        fig_sobol(d["sens"], plt)
        fig_morris(d["sens"], plt)
        fig_sobol_map(d["sens"], plt)
    if "cal" in d:
        fig_posteriors(d["cal"], plt)
        fig_bias(d["cal"], plt)
    if "cov" in d:
        fig_coverage(d["cov"], plt)


# ---------------------------------------------------------------------------------------------
# tables (markdown)
# ---------------------------------------------------------------------------------------------
def md_table(header: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _runtime_stats(ds) -> dict[str, float]:
    return {
        "n": len(ds),
        "ok": int(ds.ok_mask.sum()),
        "wall_mean": float(np.nanmean(ds.info_wall)) if hasattr(ds, "info_wall") else float("nan"),
    }


def status_table(named: dict[str, Any]) -> str:
    rows = []
    for k, ds in named.items():
        s = ds.summary() if hasattr(ds, "summary") else {}
        rows.append([k, len(ds), int(ds.ok_mask.sum()), len(ds) - int(ds.ok_mask.sum()), s])
    return md_table(["campaign", "runs", "OK", "failed", "status counts"], rows)


def make_tables(blocks: dict[str, Any]) -> str:
    T: list[str] = []
    data, sur, sens = blocks.get("data"), blocks.get("sur"), blocks.get("sens")
    if data:
        T.append("### Run accounting\n")
        named = {k: data[k] for k in ("train", "test", "morris") if k in data}
        for k in ("cov_l1", "dim"):
            if k in blocks.get("extra_ds", {}):
                named[k] = blocks["extra_ds"][k]
        T.append(status_table(named))
        T.append("")
    if sur:
        T.append(
            f"### Scalar surrogates: CV (10-fold, n = {sur['n_ok_train']}) "
            f"and test (n = {sur['n_ok_test']}) scores\n"
        )
        rows = []
        for s in SCALARS:
            for nm in ("GP", "GP-log", "PCE", "Quad", "Mean"):
                cv, te = sur["scalar"]["cv"][(nm, s)], sur["scalar"]["test"][(nm, s)]
                rows.append(
                    [s, nm, f"{cv['q2']:.4f}", f"{cv['coverage95']:.2f}", f"{te['q2']:.4f}",
                     f"{te['rmse']:.3g}", f"{te['cov68']:.2f}", f"{te['cov95']:.2f}"]
                )  # fmt: skip
        hdr = ["output", "model", "Q2 CV", "cov95 CV", "Q2 test", "RMSE test"]
        T.append(md_table(hdr + ["cov68 test", "cov95 test"], rows))
        T.append("")
        T.append("### Scalar learning curves (test Q2, GP | PCE)\n")
        sizes = sur["sizes"]
        rows = []
        for s in SCALARS:
            g = [f"{c['q2']:.4f}" for c in sur["scalar"]["lc"][("GP", s)]]
            gl = [f"{c['q2']:.4f}" for c in sur["scalar"]["lc"][("GP-log", s)]]
            p = [f"{c['q2']:.4f}" for c in sur["scalar"]["lc"][("PCE", s)]]
            rows.append([s, "GP"] + g)
            rows.append(["", "GP-log"] + gl)
            rows.append(["", "PCE"] + p)
        T.append(md_table(["output", "model"] + [f"n={n}" for n in sizes], rows))
        T.append("")
        T.append("### Field surrogates (weighted POD + GP)\n")
        rows = []
        for f in FIELDS:
            r = sur["field"][f]
            rows.append([f, r["n_modes"], r["k_99"], r["k_9999"], f"{r['cv']['q2_w']:.4f}",
                         f"{r['test']['q2_w']:.4f}", f"{r['test']['trunc_q2']:.5f}",
                         f"{r['test']['cov68']:.2f}", f"{r['test']['cov95']:.2f}"])  # fmt: skip
        T.append(md_table(["field", "modes", "k(99 %)", "k(99.99 %)", "Q2_W CV (5-fold)",
                           "Q2_W test", "POD truncation Q2", "cov68", "cov95"], rows))  # fmt: skip
        T.append("")
        rows = []
        for f in FIELDS:
            rows.append([f] + [f"{c['q2_w']:.4f}" for c in sur["field"][f]["lc"]])
        T.append("Field learning curves (test Q2_W):\n")
        T.append(md_table(["field"] + [f"n={n}" for n in sizes], rows))
        T.append("")
    if sens:
        T.append("### Sobol indices (GP surrogate; 95 % bootstrap CI) and Morris (solver)\n")
        rows = []
        for s in SCALARS:
            g = sens["surrogate"][s]
            cells = []
            for i in range(len(NAMES)):
                cells.append(
                    f"{g.S[i]:.2f} [{g.S_conf[0][i]:.2f},{g.S_conf[1][i]:.2f}] / "
                    f"{g.ST[i]:.2f} [{g.ST_conf[0][i]:.2f},{g.ST_conf[1][i]:.2f}]"
                )
            rows.append([s] + cells)
        T.append(md_table(["output (S / ST)"] + NAMES, rows))
        T.append("")
        rows = []
        for s in SCALARS:
            if s in sens["morris"]:
                m = sens["morris"][s]
                rows.append(
                    [s] + [f"{m.mu_star[i]:.3g} / {m.sigma[i]:.3g}" for i in range(len(NAMES))]
                )
        T.append(md_table(["output (mu* / sigma)"] + NAMES, rows))
        T.append("")
        rows = []
        for f, mp in sens["map"].items():
            rows.append(
                [f] + [f"{mp['S_agg'][i]:.2f} / {mp['ST_agg'][i]:.2f}" for i in range(len(NAMES))]
            )
        T.append("Variance-weighted aggregated field Sobol (S / ST):\n")
        T.append(md_table(["field"] + NAMES, rows))
        T.append("")
    return "\n".join(T)


def _arr(x):
    return np.asarray(x, float)


def run_analysis(st: str, a, force: set[str]) -> None:
    """Run the analysis stage ``st`` (and its dependencies); ``all``/``tables`` also write the
    figures and tables. Solver campaigns are never launched from here except ``all``."""
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    data = cached("data_l0", lambda: stage_data_l0(a.workers), force)
    if st == "surrogates":
        cached("surrogates", lambda: stage_surrogates(data), force)
        return
    if st == "sensitivity":
        cached("sensitivity", lambda: stage_sensitivity(data), force)
        return
    l1 = cached("data_l1", lambda: stage_data_l1(a.workers), force)
    if st == "calibration":
        cached("calibration", lambda: stage_calibration(data, l1), force)
        return
    if st == "coverage":
        cal = cached("calibration", lambda: stage_calibration(data, l1), force)
        cached("coverage", lambda: stage_coverage(data, l1, cal), force)
        return
    conv = cached("conv", lambda: stage_conv(a.workers), force)
    dim = cached("dim", lambda: stage_dim(a.workers), force)
    sur = cached("surrogates", lambda: stage_surrogates(data), force)
    hza = cached("hazard_analysis", lambda: stage_hazard_analysis(data), force)
    sens = cached("sensitivity", lambda: stage_sensitivity(data), force)
    dima = cached("dimensional", lambda: stage_dimensional(data, dim), force)
    cal = cached("calibration", lambda: stage_calibration(data, l1), force)
    cov = cached("coverage", lambda: stage_coverage(data, l1, cal), force)
    blocks: dict[str, Any] = {"data": data, "conv": conv, "sur": sur, "sens": sens}
    blocks["extra_ds"] = {
        "cov_l1": l1["cov_l1"], "dim": dim["ds"],
    }  # fmt: skip
    make_figures(conv=conv, data=data, hza=hza, sur=sur, sens=sens, cal=cal, cov=cov)
    (RES / "tables.md").write_text(make_tables(blocks))
    save_json("dimensional.json", dima)
    save_json("hazard.json", {k: v for k, v in hza.items() if k not in ("U", "snap_uy", "St")})
    log("analysis complete")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stage", default="all")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", nargs="*", default=[])
    a = ap.parse_args(argv)
    force = set(a.force)
    st = a.stage
    if st == "conv":
        cached("conv", lambda: stage_conv(a.workers), force)
    if st == "data_l0":
        cached("data_l0", lambda: stage_data_l0(a.workers), force)
    if st == "data_l1":
        cached("data_l1", lambda: stage_data_l1(a.workers), force)
    if st == "dim":
        cached("dim", lambda: stage_dim(a.workers), force)
    if st in ("surrogates", "sensitivity", "calibration", "coverage", "tables", "all"):
        run_analysis(st, a, force)


if __name__ == "__main__":
    main()
