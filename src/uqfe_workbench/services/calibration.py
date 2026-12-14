"""Calibration service (WP5 §4.5): observations, model assembly, engines, diagnostics, coverage.

Pure Python (no Qt). Thin adapter over ``uqkit.calibration`` (Laplace / adaptive Metropolis /
ensemble sampler / tempered SMC), with progress + cancellation implemented by wrapping the
log-posterior evaluations (the uqkit engines are monolithic, so progress is the fraction of the
expected number of posterior evaluations; SMC progress is coarse because the number of stages is
adaptive). Surrogates are any object with ``predict(X, return_std=True) -> (mean, std)``.

Statistical conventions: likelihood ``N(y | mu(theta) + b, noise^2 + s(theta)^2 + v_b)`` with
surrogate predictive std ``s`` (optional) and discretisation-bias mean ``b`` / variance ``v_b``
(SPEC U-g); diagnostics are split-R-hat / bulk ESS (Vehtari et al. 2021, via uqkit); binomial CIs
for coverage use the Wilson score interval (Wilson 1927).
"""

from __future__ import annotations

import csv
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from uqkit.calibration import (
    GaussianLikelihood,
    LaplaceResult,
    LogPosterior,
    adaptive_metropolis,
    effective_sample_size,
    empirical_coverage,
    ensemble_sampler,
    laplace_approximation,
    mcse_mean,
    smc_sampler,
    split_rhat,
)
from uqkit.space import ParameterSpace

ENGINES = ("laplace", "metropolis", "ensemble", "smc")
RHAT_FLAG = 1.01
Progress = Callable[[float, str], None]


class CalibrationCancelled(Exception):
    """Raised inside an engine when the cancel flag is set."""


# ---------------------------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------------------------
@dataclass
class ObservationSet:
    names: list[str]
    values: np.ndarray  # (k,)
    noise_std: np.ndarray  # (k,)
    source: str = "manual"  # manual | csv | synthetic
    theta_true: dict[str, float] | None = None
    level: int | None = None  # mesh level used to generate synthetic data
    train_level: int | None = None  # level the surrogates were trained at
    seed: int | None = None
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.values = np.asarray(self.values, float).reshape(-1)
        self.noise_std = np.broadcast_to(
            np.asarray(self.noise_std, float), self.values.shape
        ).copy()
        if len(self.names) != self.values.size:
            raise ValueError("names and values must have the same length")
        if np.any(self.noise_std <= 0):
            raise ValueError("noise_std must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "names": list(self.names),
            "values": self.values.tolist(),
            "noise_std": self.noise_std.tolist(),
            "source": self.source,
            "theta_true": self.theta_true,
            "level": self.level,
            "train_level": self.train_level,
            "seed": self.seed,
        }


def observations_manual(names: Sequence[str], values, noise_std) -> ObservationSet:
    return ObservationSet(list(names), np.asarray(values, float), np.asarray(noise_std, float))


def observations_from_csv(path: str | Path) -> ObservationSet:
    """CSV with header ``name,value,noise_std`` (one row per observable)."""
    names, vals, sds = [], [], []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            names.append(row["name"].strip())
            vals.append(float(row["value"]))
            sds.append(float(row["noise_std"]))
    if not names:
        raise ValueError("no observations found in CSV")
    return ObservationSet(names, np.array(vals), np.array(sds), source="csv")


def observations_to_csv(obs: ObservationSet, path: str | Path) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["name", "value", "noise_std"])
        for n, v, s in zip(obs.names, obs.values, obs.noise_std, strict=True):
            w.writerow([n, repr(float(v)), repr(float(s))])


def solver_truth_fn(
    level: int, mode: str = "steady", extra: dict[str, Any] | None = None
) -> Callable[[dict[str, float]], dict[str, float]]:
    """Truth generator running the FE solver (``ufe_uq.CylinderModel``) at mesh ``level``.

    Returns ``f(params) -> {qoi: value}``; raises RuntimeError if the run is not OK.
    """
    from ufe_uq.model import CylinderModel

    model = CylinderModel(level=level, mode=mode)

    def f(params: dict[str, float]) -> dict[str, float]:
        p = dict(params)
        p.update(extra or {})
        res = model(p)
        if not res.ok:
            raise RuntimeError(
                f"solver run failed: {res.status.name} {res.info.get('message', '')}"
            )
        return dict(res.scalars)

    return f


def synthetic_observations(
    truth_fn: Callable[[dict[str, float]], dict[str, float]],
    theta_true: dict[str, float],
    names: Sequence[str],
    noise_std,
    seed: int = 0,
    level: int | None = None,
    train_level: int | None = None,
) -> ObservationSet:
    """Synthetic data: ``truth_fn(theta_true)`` (e.g. :func:`solver_truth_fn` at a finer level than
    the surrogate training level, to avoid an inverse crime) plus Gaussian noise.

    Records level and seed; warns if ``level <= train_level``.
    """
    names = list(names)
    out = truth_fn(dict(theta_true))
    clean = np.array([float(out[n]) for n in names])
    sd = np.broadcast_to(np.asarray(noise_std, float), clean.shape)
    rng = np.random.default_rng(seed)
    y = clean + sd * rng.standard_normal(clean.shape)
    obs = ObservationSet(names, y, sd, "synthetic", dict(theta_true), level, train_level, seed)
    if level is not None and train_level is not None and level <= train_level:
        msg = (
            f"synthetic data level ({level}) is not finer than the surrogate training level "
            f"({train_level}): inverse crime, the posterior will look better than reality"
        )
        obs.warnings.append(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
    return obs


def estimate_discretisation_bias(fine, coarse, names: Sequence[str] | None = None):
    """Bias (mean, variance) of ``fine - coarse`` from paired runs.

    ``fine``/``coarse``: arrays (n, k), or uqkit Datasets at the same design points (then ``names``
    selects the scalar QoIs). Returns ``(mean (k,), var (k,))``; the variance is that of the
    paired differences (>= 0, zero if n < 2).
    """
    if hasattr(fine, "scalars"):
        if names is None:
            raise ValueError("names required for Dataset input")
        ok = fine.ok_mask & coarse.ok_mask
        fine = np.stack([fine.scalars[n][ok] for n in names], axis=1)
        coarse = np.stack([coarse.scalars[n][ok] for n in names], axis=1)
    diff = np.asarray(fine, float) - np.asarray(coarse, float)
    if diff.ndim == 1:
        diff = diff[:, None]
    var = diff.var(axis=0, ddof=1) if diff.shape[0] > 1 else np.zeros(diff.shape[1])
    return diff.mean(axis=0), var


# ---------------------------------------------------------------------------------------------
# Model assembly
# ---------------------------------------------------------------------------------------------
def _predict(sur: Any, X: np.ndarray, col: int | None) -> tuple[np.ndarray, np.ndarray]:
    try:
        out = sur.predict(X, return_std=True)
        mu, sd = np.asarray(out[0], float), np.asarray(out[1], float)
    except TypeError:
        mu, sd = np.asarray(sur.predict(X), float), None
    n = X.shape[0]
    mu = mu.reshape(n, -1)
    sd = np.zeros_like(mu) if sd is None else sd.reshape(n, -1)
    c = 0 if col is None else col
    return mu[:, c], sd[:, c]


def _bounds_of(dist: Any) -> tuple[float, float]:
    lo, hi = dist.support
    if not np.isfinite(lo):
        lo = float(dist.ppf(1e-6))
    if not np.isfinite(hi):
        hi = float(dist.ppf(1 - 1e-6))
    return float(lo), float(hi)


@dataclass
class CalibrationModel:
    """Assembled calibration problem.

    surrogates: observable name -> surrogate, or ``(surrogate, column)`` for multi-output ones.
    Surrogate inputs are all parameters of ``space`` in ``space.names`` order, with non-calibrated
    ones fixed at ``fixed`` (default: their nominal value).
    """

    obs: ObservationSet
    surrogates: dict[str, Any]
    space: ParameterSpace
    calibrated: list[str]
    fixed: dict[str, float] = field(default_factory=dict)
    include_surrogate_var: bool = True
    bias_mean: np.ndarray | None = None
    bias_var: np.ndarray | None = None
    field_surrogate: Any = None  # optional, predict(X, return_std=True) -> (n, m) field
    field_coords: np.ndarray | None = None  # (m, 2) for the field map

    def __post_init__(self) -> None:
        for n in self.obs.names:
            if n not in self.surrogates:
                raise ValueError(f"no surrogate assigned to observable {n!r}")
        for p in self.calibrated:
            if p not in self.space.names:
                raise ValueError(f"unknown parameter {p!r}")
        if not self.calibrated:
            raise ValueError("no calibrated parameters")
        k = len(self.obs.names)
        self.bias_mean = (
            np.zeros(k) if self.bias_mean is None else np.asarray(self.bias_mean, float)
        )
        self.bias_var = np.zeros(k) if self.bias_var is None else np.asarray(self.bias_var, float)
        nominal = self.space.nominal()
        full = {n: float(nominal[n]) for n in self.space.names}
        full.update({k_: float(v) for k_, v in self.fixed.items()})
        self.fixed = full
        self._idx = [self.space.names.index(p) for p in self.calibrated]
        self._base = np.array([full[n] for n in self.space.names])

    # -- parameters ---------------------------------------------------------------------------
    @property
    def dim(self) -> int:
        return len(self.calibrated)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        b = [_bounds_of(self.space[p].dist) for p in self.calibrated]
        return np.array([x[0] for x in b]), np.array([x[1] for x in b])

    def full_X(self, thetas: np.ndarray) -> np.ndarray:
        thetas = np.atleast_2d(np.asarray(thetas, float))
        X = np.tile(self._base, (thetas.shape[0], 1))
        X[:, self._idx] = thetas
        return X

    def logprior(self, theta: np.ndarray) -> np.ndarray | float:
        theta = np.asarray(theta, float)
        total = 0.0
        for j, p in enumerate(self.calibrated):
            dist, x = self.space[p].dist, theta[..., j]
            if dist.kind == "normal":  # fast paths: scipy frozen-rv construction dominates
                total = (
                    total
                    - 0.5 * ((x - dist.mu) / dist.sigma) ** 2
                    - np.log(dist.sigma * np.sqrt(2 * np.pi))
                )
            elif dist.kind == "uniform":
                total = total + np.where(
                    (x >= dist.lo) & (x <= dist.hi), -np.log(dist.hi - dist.lo), -np.inf
                )
            else:
                total = total + dist.logpdf(x)
        return total

    def prior_sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return np.stack([self.space[p].dist.sample(n, rng) for p in self.calibrated], axis=1)

    def prior_pdfs(self) -> list[Callable]:
        return [self.space[p].dist.pdf for p in self.calibrated]

    # -- prediction ---------------------------------------------------------------------------
    def predict_obs(self, thetas: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean (n, k) incl. bias mean and variance (n, k) = surrogate var (opt.) + bias var."""
        X = self.full_X(thetas)
        means, vars_ = [], []
        for i, n in enumerate(self.obs.names):
            s = self.surrogates[n]
            sur, col = s if isinstance(s, tuple) else (s, None)
            mu, sd = _predict(sur, X, col)
            means.append(mu + self.bias_mean[i])
            vars_.append((sd**2 if self.include_surrogate_var else 0.0 * sd) + self.bias_var[i])
        return np.stack(means, axis=1), np.stack(vars_, axis=1)

    def likelihood(self) -> GaussianLikelihood:
        return GaussianLikelihood(
            self.obs.values, self.obs.noise_std**2, self.predict_obs, batched=True
        )

    def log_posterior(self) -> LogPosterior:
        lo, hi = self.bounds
        return LogPosterior(self.likelihood(), self.logprior, bounds=(lo, hi))

    def theta_true_vector(self) -> np.ndarray | None:
        t = self.obs.theta_true
        if not t or any(p not in t for p in self.calibrated):
            return None
        return np.array([t[p] for p in self.calibrated])


# ---------------------------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------------------------
DEFAULT_SETTINGS: dict[str, dict[str, Any]] = {
    "laplace": {"n_starts": 6, "rel_step": 1e-3, "n_samples": 2000, "seed": 0},
    "metropolis": {
        "n_chains": 4,
        "n_draws": 1000,
        "n_burn": 500,
        "thin": 1,
        "seed": 0,
        "init": "laplace",
    },
    "ensemble": {
        "n_walkers": 16,
        "n_draws": 500,
        "n_burn": 300,
        "thin": 1,
        "a": 2.0,
        "seed": 0,
        "init": "laplace",
    },
    "smc": {"n_particles": 1000, "ess_frac": 0.5, "n_mcmc": 5, "seed": 0},
}


@dataclass
class CalibrationResult:
    engine: str
    param_names: list[str]
    settings: dict[str, Any]
    samples: np.ndarray | None  # (chains, draws, d) for MCMC engines
    flat: np.ndarray  # (N, d) pooled posterior samples
    laplace: LaplaceResult | None = None
    log_evidence: float | None = None
    acceptance: np.ndarray | None = None
    logp: np.ndarray | None = None
    n_evals: int = 0
    wall_time: float = 0.0
    seed: int | None = None


class _Monitor:
    """Counts posterior evaluations, reports progress and raises on cancel."""

    def __init__(self, total: int | None, progress: Progress | None, cancel, label: str):
        self.total, self.progress, self.cancel, self.label = total, progress, cancel, label
        self.n = 0
        self._last = -1.0

    def tick(self, k: int = 1) -> None:
        c = self.cancel
        if c is not None and (c() if callable(c) else c.is_set()):
            raise CalibrationCancelled("calibration cancelled")
        self.n += k
        if self.progress is not None:
            frac = (
                min(0.99, self.n / self.total)
                if self.total
                else min(0.95, 1 - 1 / (1 + self.n / 4000))
            )
            if frac - self._last >= 0.01:
                self._last = frac
                self.progress(frac, f"{self.label}: {self.n} evaluations")


def _starts(model: CalibrationModel, lap: LaplaceResult | None, n: int, init: str, seed: int):
    rng = np.random.default_rng(seed)
    lp = model.log_posterior()
    if init == "laplace" and lap is not None:
        x = rng.multivariate_normal(lap.mean, lap.cov, size=4 * n)
    else:
        x = model.prior_sample(4 * n, rng)
    ok = np.isfinite(lp.batch(x))
    x = x[ok]
    if x.shape[0] < n:
        raise RuntimeError("could not find finite-posterior starting points")
    return x[:n]


def run_calibration(
    model: CalibrationModel,
    engine: str,
    settings: dict[str, Any] | None = None,
    progress: Progress | None = None,
    cancel: Any = None,
) -> CalibrationResult:
    """Run one engine. ``cancel``: threading.Event-like (``is_set``) or a ``() -> bool`` callable;
    raises :class:`CalibrationCancelled` when set. ``progress(fraction, message)``."""
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    st = {**DEFAULT_SETTINGS[engine], **(settings or {})}
    t0 = time.perf_counter()
    lp = model.log_posterior()
    lo, hi = model.bounds
    d = model.dim
    seed = st.get("seed")

    def finish(**kw):
        return CalibrationResult(
            engine, list(model.calibrated), st, wall_time=time.perf_counter() - t0, seed=seed, **kw
        )

    def run_laplace(mon: _Monitor | None, n_starts: int) -> LaplaceResult:
        def f(x):
            if mon:
                mon.tick()
            return lp(x)

        return laplace_approximation(
            f, (lo, hi), n_starts=n_starts, seed=seed, rel_step=st.get("rel_step", 1e-3)
        )

    if engine == "laplace":
        mon = _Monitor(None, progress, cancel, "laplace")
        lap = run_laplace(mon, st["n_starts"])
        flat = lap.sample(st["n_samples"], seed=seed)
        if progress:
            progress(1.0, "laplace: done")
        return finish(
            samples=None, flat=flat, laplace=lap, log_evidence=lap.log_evidence, n_evals=mon.n
        )

    if engine in ("metropolis", "ensemble"):
        lap = None
        if st["init"] == "laplace":
            try:
                lap = run_laplace(_Monitor(None, None, cancel, "init"), 3)
            except np.linalg.LinAlgError:
                lap = None
        if engine == "metropolis":
            nc, thin = st["n_chains"], st["thin"]
            total = nc * (st["n_burn"] + st["n_draws"] * thin)
            mon = _Monitor(total, progress, cancel, "metropolis")

            def f1(x):
                mon.tick()
                return lp(x)

            x0 = _starts(model, lap, nc, st["init"], (seed or 0) + 1)
            pc = None if lap is None else lap.cov
            r = adaptive_metropolis(
                f1, x0, st["n_draws"], st["n_burn"], thin, prop_cov=pc, seed=seed
            )
        else:
            nw, thin = st["n_walkers"], st["thin"]
            total = nw * (st["n_burn"] + st["n_draws"] * thin) + nw
            mon = _Monitor(total, progress, cancel, "ensemble")

            def fb(Z):
                mon.tick(len(Z))
                return lp.batch(Z)

            x0 = _starts(model, lap, nw, st["init"], (seed or 0) + 1)
            r = ensemble_sampler(
                fb, x0, st["n_draws"], st["n_burn"], thin, a=st["a"], vectorized=True, seed=seed
            )
        if progress:
            progress(1.0, f"{engine}: done")
        return finish(
            samples=r.samples,
            flat=r.samples.reshape(-1, d),
            laplace=lap,
            acceptance=r.acceptance,
            logp=r.logp,
            n_evals=mon.n,
        )

    # smc
    ll = model.likelihood()
    mon = _Monitor(None, progress, cancel, "smc")

    def llf(X):
        mon.tick()
        return ll.log_prob_batch(X)

    r = smc_sampler(
        llf,
        model.logprior,
        model.prior_sample,
        n_particles=st["n_particles"],
        ess_frac=st["ess_frac"],
        n_mcmc=st["n_mcmc"],
        seed=seed,
    )
    if progress:
        progress(1.0, "smc: done")
    return finish(
        samples=None,
        flat=r.particles,
        log_evidence=r.log_evidence,
        acceptance=np.asarray(r.acceptance),
        n_evals=mon.n,
    )


# ---------------------------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------------------------
def discard_warmup(samples: np.ndarray, frac: float) -> np.ndarray:
    """Drop the first ``frac`` of retained draws (chains, draws, d)."""
    return samples[:, int(round(frac * samples.shape[1])) :, :]


def diagnostics_table(res: CalibrationResult, discard: float = 0.0) -> list[dict[str, Any]]:
    """One row per parameter: mean, sd, q2.5, q97.5, mcse, ess, rhat, acceptance, flag.

    R-hat / ESS / MCSE only for multi-draw chain engines (NaN otherwise); ``flag`` is True when
    R-hat > 1.01. ``discard`` drops that fraction of the retained draws first."""
    s = res.samples
    if s is not None:
        s = discard_warmup(s, discard)
        flat = s.reshape(-1, s.shape[2])
        rh, es = np.atleast_1d(split_rhat(s)), np.atleast_1d(effective_sample_size(s))
        mc = np.atleast_1d(mcse_mean(s))
        acc = float(np.mean(res.acceptance))
    else:
        flat = res.flat
        rh = es = mc = np.full(flat.shape[1], np.nan)
        acc = float(np.mean(res.acceptance)) if res.acceptance is not None else float("nan")
    q = np.percentile(flat, [2.5, 97.5], axis=0)
    rows = []
    for j, n in enumerate(res.param_names):
        rows.append(
            {
                "name": n,
                "mean": float(flat[:, j].mean()),
                "sd": float(flat[:, j].std(ddof=1)),
                "q2.5": float(q[0, j]),
                "q97.5": float(q[1, j]),
                "mcse": float(mc[j]),
                "ess": float(es[j]),
                "rhat": float(rh[j]),
                "acceptance": acc,
                "flag": bool(np.isfinite(rh[j]) and rh[j] > RHAT_FLAG),
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------
# Posterior predictive
# ---------------------------------------------------------------------------------------------
@dataclass
class PredictiveResult:
    names: list[str]
    observed: np.ndarray
    noise_std: np.ndarray
    mean: np.ndarray  # (k,) posterior-predictive mean of the model output (incl. bias)
    std: np.ndarray  # (k,) std of the model output (posterior spread + surrogate var)
    lo: np.ndarray  # 2.5 % of y_rep (incl. observation noise)
    hi: np.ndarray  # 97.5 %
    draws: np.ndarray  # (n, k) y_rep


def _subsample(flat: np.ndarray, n: int, seed: int) -> np.ndarray:
    if flat.shape[0] <= n:
        return flat
    idx = np.random.default_rng(seed).choice(flat.shape[0], n, replace=False)
    return flat[idx]


def posterior_predictive(
    model: CalibrationModel, flat: np.ndarray, n: int = 500, seed: int = 0
) -> PredictiveResult:
    th = _subsample(np.atleast_2d(flat), n, seed)
    mu, var = model.predict_obs(th)
    rng = np.random.default_rng(seed + 1)
    tot_sd = np.sqrt(var + model.obs.noise_std[None, :] ** 2)
    rep = mu + tot_sd * rng.standard_normal(mu.shape)
    return PredictiveResult(
        list(model.obs.names),
        model.obs.values,
        model.obs.noise_std,
        mu.mean(0),
        np.sqrt(mu.var(0) + var.mean(0)),
        np.percentile(rep, 2.5, axis=0),
        np.percentile(rep, 97.5, axis=0),
        rep,
    )


def field_predictive(
    model: CalibrationModel, flat: np.ndarray, n: int = 100, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior-predictive field mean and std (m,) through ``model.field_surrogate``
    (total variance = spread of the means across the posterior + mean surrogate variance)."""
    if model.field_surrogate is None:
        raise ValueError("no field surrogate selected")
    th = _subsample(np.atleast_2d(flat), n, seed)
    X = model.full_X(th)
    try:
        out = model.field_surrogate.predict(X, return_std=True)
        mu, sd = np.asarray(out[0], float), np.asarray(out[1], float)
    except TypeError:
        mu, sd = np.asarray(model.field_surrogate.predict(X), float), np.zeros((len(X), 1))
    var = mu.var(axis=0) + (sd**2).mean(axis=0) * (1.0 if model.include_surrogate_var else 0.0)
    return mu.mean(axis=0), np.sqrt(var)


# ---------------------------------------------------------------------------------------------
# Coverage experiment
# ---------------------------------------------------------------------------------------------
@dataclass
class CoverageResult:
    param_names: list[str]
    levels: np.ndarray
    empirical: np.ndarray  # (L, d)
    ci_lo: np.ndarray  # (L, d) Wilson 95 % interval
    ci_hi: np.ndarray
    n_truths: int
    engine: str


def wilson_interval(k: np.ndarray, n: int, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(k, float) / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return np.clip(c - h, 0, 1), np.clip(c + h, 0, 1)


def coverage_experiment(
    model: CalibrationModel,
    truths: np.ndarray,
    truth_fn: Callable[[dict[str, float]], np.ndarray] | None = None,
    engine: str = "laplace",
    settings: dict[str, Any] | None = None,
    levels: Sequence[float] = (0.5, 0.8, 0.95),
    seed: int = 0,
    progress: Progress | None = None,
    cancel: Any = None,
) -> CoverageResult:
    """Calibrate against synthetic data generated at each truth (rows of ``truths`` (J, d)) and
    report empirical vs nominal credible-interval coverage (``uqkit.calibration.coverage``).

    ``truth_fn(params dict) -> observable vector (k,)`` (default: the surrogate means, i.e. an
    inverse crime, which tests inference only). Noise is drawn with the observation noise std."""
    truths = np.atleast_2d(np.asarray(truths, float))
    rng = np.random.default_rng(seed)
    sets = []
    for j, th in enumerate(truths):
        if truth_fn is None:
            y0 = model.predict_obs(th[None, :])[0][0] - model.bias_mean
        else:
            y0 = np.asarray(truth_fn(dict(zip(model.calibrated, th, strict=True))), float)
        y = y0 + model.obs.noise_std * rng.standard_normal(y0.shape)
        obs_j = ObservationSet(
            list(model.obs.names),
            y,
            model.obs.noise_std,
            "synthetic",
            dict(zip(model.calibrated, th.tolist(), strict=True)),
            seed=seed,
        )
        mj = CalibrationModel(
            obs_j,
            model.surrogates,
            model.space,
            model.calibrated,
            model.fixed,
            model.include_surrogate_var,
            model.bias_mean,
            model.bias_var,
        )
        st = {**(settings or {}), "seed": seed + j}
        r = run_calibration(mj, engine, st, cancel=cancel)
        sets.append(r.flat)
        if progress:
            progress((j + 1) / len(truths), f"coverage: {j + 1}/{len(truths)}")
    emp = empirical_coverage(truths, sets, levels)
    lo, hi = wilson_interval(emp * len(truths), len(truths))
    return CoverageResult(
        list(model.calibrated), np.asarray(levels, float), emp, lo, hi, len(truths), engine
    )


# ---------------------------------------------------------------------------------------------
# Project record
# ---------------------------------------------------------------------------------------------
def calibration_record(
    name: str,
    model: CalibrationModel,
    result: CalibrationResult,
    coverage: CoverageResult | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record stored in ``project.calibrations[name]`` (live objects + JSON-able metadata).

    ``context`` (for the exported ``script``): ``space`` (ParameterSpace dict), ``assignment``
    (observable -> (surrogate name, column)), ``specs`` (surrogate name -> ``surrogate_spec``),
    ``field_surrogate`` (name or None)."""
    rec = {
        "name": name,
        "obs": model.obs.to_dict(),
        "calibrated": list(model.calibrated),
        "fixed": dict(model.fixed),
        "include_surrogate_var": model.include_surrogate_var,
        "bias_mean": model.bias_mean.tolist(),
        "bias_var": model.bias_var.tolist(),
        "surrogates": {
            n: (s[1] if isinstance(s, tuple) else None) for n, s in model.surrogates.items()
        },
        "engine": result.engine,
        "settings": result.settings,
        "seed": result.seed,
        "wall_time": result.wall_time,
        "model": model,
        "result": result,
        "coverage": coverage,
    }
    if context:
        rec["script"] = calibration_script(rec, context)
    return rec


def calibration_script(rec: dict[str, Any], context: dict[str, Any]) -> str:
    """Runnable script: refits the surrogates from their datasets, rebuilds the model and reruns
    the same engine with the recorded settings and seed."""
    keep = {
        "obs": rec["obs"], "calibrated": rec["calibrated"], "fixed": rec["fixed"],
        "include_surrogate_var": rec["include_surrogate_var"], "bias_mean": rec["bias_mean"],
        "bias_var": rec["bias_var"], "engine": rec["engine"], "settings": rec["settings"],
        "space": context["space"], "specs": context["specs"],
        "assignment": {k: list(v) for k, v in context["assignment"].items()},
        "field_surrogate": context.get("field_surrogate"),
    }  # fmt: skip
    return f'''#!/usr/bin/env python3
"""Calibration {rec["name"]!r} ({rec["engine"]}), generated by uqfe_workbench. Seed: {rec["seed"]}.

Refits the surrogates from their datasets, rebuilds the model and reruns the engine.
"""

import numpy as np

from uqfe_workbench.services.calibration import ObservationSet, assemble_model, run_calibration
from uqfe_workbench.services.surrogates import fit_from_spec, project_records

CONFIG = {keep!r}


def main() -> None:
    c = CONFIG
    records = {{}}
    for name, spec in c["specs"].items():
        fitted = fit_from_spec(spec)
        scalar, fld = (fitted, None) if fitted.kind == "scalar" else (None, fitted)
        records[name] = project_records(name, scalar, fld, spec["dataset"])[name]
    o = c["obs"]
    obs = ObservationSet(o["names"], np.array(o["values"]), np.array(o["noise_std"]))
    model = assemble_model(
        c["space"], records, obs, {{k: tuple(v) for k, v in c["assignment"].items()}},
        c["calibrated"], c["fixed"], c["include_surrogate_var"], c["bias_mean"], c["bias_var"],
        c["field_surrogate"],
    )
    res = run_calibration(model, c["engine"], c["settings"])
    print(c["engine"], "finished in", round(res.wall_time, 2), "s; parameters", model.calibrated)


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------------------------
# Project-facing helpers (the UI never imports uqkit: it works through these)
# ---------------------------------------------------------------------------------------------
def space_from_dict(d: dict[str, Any]) -> ParameterSpace:
    return ParameterSpace.from_dict(d)


def space_info(d: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Rows (name, role, kind, mean, std, lo, hi, nominal) of a ``ParameterSpace.to_dict``."""
    if not d:
        return []
    sp = space_from_dict(d)
    nom = sp.nominal()
    rows = []
    for p in sp.params:
        lo, hi = _bounds_of(p.dist)
        rows.append(
            {
                "name": p.name,
                "role": p.role,
                "kind": p.dist.kind,
                "mean": p.dist.mean,
                "std": p.dist.std,
                "lo": lo,
                "hi": hi,
                "nominal": float(nom[p.name]),
            }
        )
    return rows


_REC_KEYS = ("model", "surrogate", "fitted", "fit", "object", "obj")


def resolve_surrogate(rec: Any) -> Any:
    """The predictor inside a project surrogate record (object with ``predict`` or a dict/record
    holding one under ``model`` / ``surrogate`` / ...)."""
    if hasattr(rec, "predict"):
        return rec
    for k in _REC_KEYS:
        v = rec.get(k) if isinstance(rec, dict) else getattr(rec, k, None)
        if v is not None and hasattr(v, "predict"):
            return v
    raise ValueError("surrogate record holds no object with a predict() method")


class ColumnSelect:
    """Predictor over the full parameter vector that feeds ``inner`` the columns ``idx``."""

    def __init__(self, inner: Any, idx: Sequence[int]) -> None:
        self.inner, self.idx = inner, list(idx)

    def predict(self, X, return_std: bool = False):
        return self.inner.predict(np.atleast_2d(X)[:, self.idx], return_std=return_std)


def _select_inputs(rec: Any, space_names: Sequence[str]) -> Any:
    """Predictor of a project record, fed from the full ``space`` vector (``inputs`` columns)."""
    sur = resolve_surrogate(rec)
    inputs = rec.get("inputs") if isinstance(rec, dict) else None
    if not inputs:
        return sur
    missing = [n for n in inputs if n not in space_names]
    if missing:
        raise ValueError(f"surrogate inputs {missing} are not parameters of the space")
    idx = [list(space_names).index(n) for n in inputs]
    return sur if idx == list(range(len(space_names))) else ColumnSelect(sur, idx)


def assemble_model(
    space_dict: dict[str, Any],
    surrogate_records: dict[str, Any],
    obs: ObservationSet,
    assignment: dict[str, tuple[str, int | None]],
    calibrated: Sequence[str],
    fixed: dict[str, float] | None = None,
    include_surrogate_var: bool = True,
    bias_mean=None,
    bias_var=None,
    field_surrogate: str | None = None,
    field_coords: np.ndarray | None = None,
    priors: dict[str, dict[str, Any]] | None = None,
) -> CalibrationModel:
    """Build a :class:`CalibrationModel` from project data.

    assignment: observable -> (surrogate name in ``surrogate_records``, output column or None).
    priors: optional per-parameter override ``{"name": {"kind": "normal", "mu": .., "sigma": ..}}``
    (distribution dicts as in ``ParameterSpace.to_dict``); default = the space marginals.
    """
    d = {**space_dict}
    if priors:
        d = {**d, "params": [dict(q) for q in space_dict["params"]]}
        for q in d["params"]:
            if q["name"] in priors:
                q["dist"] = priors[q["name"]]
    space = space_from_dict(d)
    sur: dict[str, Any] = {}
    for n in obs.names:
        sname, col = assignment[n]
        s = _select_inputs(surrogate_records[sname], space.names)
        sur[n] = (s, col) if col is not None else s
    fs = (
        _select_inputs(surrogate_records[field_surrogate], space.names) if field_surrogate else None
    )
    return CalibrationModel(
        obs,
        sur,
        space,
        list(calibrated),
        dict(fixed or {}),
        include_surrogate_var,
        bias_mean,
        bias_var,
        fs,
        field_coords,
    )


def make_synthetic(
    model_parts: dict[str, Any],
    theta_true: dict[str, float],
    names: Sequence[str],
    noise_std,
    seed: int = 0,
    source: str = "surrogate",
    level: int | None = None,
    train_level: int | None = None,
    mode: str = "steady",
    extra: dict[str, Any] | None = None,
) -> ObservationSet:
    """Synthetic observations for the UI: ``source`` = ``"solver"`` (FE run at ``level``) or
    ``"surrogate"`` (surrogate means; an inverse crime, flagged in ``obs.warnings``).

    ``model_parts``: ``{"space": dict, "records": {...}, "assignment": {...}}``."""
    names = list(names)
    if source == "solver":
        fn = solver_truth_fn(int(level or 0), mode, extra)
        return synthetic_observations(fn, theta_true, names, noise_std, seed, level, train_level)
    space = space_from_dict(model_parts["space"])
    surs = {}
    for n in names:
        sname, col = model_parts["assignment"][n]
        surs[n] = (_select_inputs(model_parts["records"][sname], space.names), col)

    def fn(p: dict[str, float]) -> dict[str, float]:
        x = np.array([[p.get(k, v) for k, v in space.nominal().items()]])
        return {n: float(_predict(s, x, c)[0][0]) for n, (s, c) in surs.items()}

    obs = synthetic_observations(fn, theta_true, names, noise_std, seed, None, train_level)
    msg = "synthetic data generated from the surrogate itself (inverse crime)"
    obs.warnings.append(msg)
    return obs
