"""Surrogate services: fit / validate / predict wrappers, field (POD) surrogates, sensitivity.

Pure Python (no Qt). Thin layer over ``uqkit.surrogates`` (GP, PCE, baselines, FieldSurrogate,
validation metrics), ``uqkit.reduction.WeightedPOD`` and ``uqkit.sensitivity``; FE mass weights and
node coordinates come from ``ufe_uq.fields``.

Inputs of a surrogate are the dataset columns that actually vary. PCE assumes uniform marginals on
the training (or space) bounds, mapped to the Legendre germ on [-1, 1] (Xiu & Karniadakis 2002).
"""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass
from dataclasses import field as dc_field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

from uqkit import sensitivity as sens
from uqkit.data import Dataset
from uqkit.reduction import WeightedPOD
from uqkit.space import Parameter, ParameterSpace, Uniform
from uqkit.surrogates import (
    FieldSurrogate,
    GaussianProcess,
    LinearRegression,
    MeanPredictor,
    PolynomialChaos,
    coverage,
    cross_validate,
    cross_validate_field,
    learning_curve,
    q2,
    rmse,
    uniform_to_germ,
)

KINDS = ("gp", "pce", "linear", "quadratic", "mean")


# ----------------------------------------------------------------------------------------------
# settings and regressors
# ----------------------------------------------------------------------------------------------
@dataclass
class ScalarSettings:
    kind: str = "gp"  # gp | pce | linear | quadratic | mean
    kernel: str = "matern52"  # matern52 | rbf
    ard: bool = True
    mean: str = "constant"  # constant | linear | zero
    noise: float | str | None = "fit"  # "fit" | nugget ratio | None
    n_restarts: int = 3
    seed: int = 0
    degree: int | str = "auto"  # PCE
    max_degree: int = 6
    q: float = 1.0
    method: str = "ls"  # ls | omp

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BoxPCE:
    """PCE on a box: maps physical inputs to the Legendre germ (picklable)."""

    def __init__(self, s: ScalarSettings, lower=None, upper=None) -> None:
        self.s, self.lower, self.upper = s, lower, upper

    def fit(self, X, y) -> BoxPCE:
        X = np.atleast_2d(np.asarray(X, float))
        self.lo_ = X.min(0) if self.lower is None else np.asarray(self.lower, float)
        self.hi_ = X.max(0) if self.upper is None else np.asarray(self.upper, float)
        self.hi_ = np.where(self.hi_ > self.lo_, self.hi_, self.lo_ + 1.0)
        self.pce_ = PolynomialChaos(
            "legendre", self.s.degree, self.s.max_degree, self.s.q, self.s.method
        ).fit(uniform_to_germ(X, self.lo_, self.hi_), y)
        return self

    def predict(self, X, return_std: bool = False):
        return self.pce_.predict(uniform_to_germ(np.atleast_2d(X), self.lo_, self.hi_), return_std)

    @property
    def degree_(self) -> int:
        return int(self.pce_.degree_)

    @property
    def n_terms_(self) -> int:
        return int(self.pce_.alphas_.shape[0])

    def sobol_indices(self):
        return self.pce_.sobol_indices()


def make_regressor(s: ScalarSettings, lower=None, upper=None):
    """Unfitted regressor (``fit(X, y)`` / ``predict(X, return_std)``) from the settings."""
    if s.kind == "gp":
        return GaussianProcess(s.kernel, s.ard, s.mean, s.noise, s.n_restarts, s.seed)
    if s.kind == "pce":
        return BoxPCE(s, lower, upper)
    if s.kind == "linear":
        return LinearRegression(False)
    if s.kind == "quadratic":
        return LinearRegression(True)
    if s.kind == "mean":
        return MeanPredictor()
    raise ValueError(f"unknown surrogate kind {s.kind!r}")


def varying_inputs(ds: Dataset) -> list[str]:
    """Dataset parameter columns with non-zero spread among OK rows."""
    X = ds.X[ds.ok_mask] if ds.ok_mask.any() else ds.X
    return [n for n, c in zip(ds.param_names, X.T, strict=True) if np.ptp(c) > 0]


def _xy(ds: Dataset, inputs: list[str], output: str, kind: str = "scalar"):
    idx = [ds.param_names.index(n) for n in inputs]
    y = ds.scalars[output] if kind == "scalar" else ds.fields[output]
    ok = ds.ok_mask & np.isfinite(y if y.ndim == 1 else y.sum(1))
    return ds.X[ok][:, idx], y[ok]


def _bounds(
    ds: Dataset, inputs: list[str], space: ParameterSpace | None
) -> tuple[np.ndarray, np.ndarray]:
    idx = [ds.param_names.index(n) for n in inputs]
    X = (ds.X[ds.ok_mask] if ds.ok_mask.any() else ds.X)[:, idx]
    lo, hi = X.min(0), X.max(0)
    if space is not None:
        b = space.bounds()
        for j, n in enumerate(inputs):
            if n in space.names:
                lo[j], hi[j] = b[space.names.index(n)]
    return lo, hi


# ----------------------------------------------------------------------------------------------
# records
# ----------------------------------------------------------------------------------------------
@dataclass
class SurrogateRecord:
    """A fitted surrogate set: one model per scalar output, or one field surrogate."""

    kind: str  # "scalar" | "field"
    inputs: list[str]
    settings: ScalarSettings
    models: dict[str, Any]  # output -> fitted regressor (scalar) | {field: FieldSurrogate}
    lower: np.ndarray
    upper: np.ndarray
    n_train: int
    field_name: str = ""
    level: int | None = None
    field_settings: FieldSettings | None = None
    cv: dict[str, Any] = dc_field(default_factory=dict)

    @property
    def outputs(self) -> list[str]:
        return list(self.models)

    def space(self) -> ParameterSpace:
        """Uniform box over the inputs (for sensitivity sampling)."""
        return ParameterSpace(
            [
                Parameter(n, Uniform(float(a), float(b)))
                for n, a, b in zip(self.inputs, self.lower, self.upper, strict=True)
            ]
        )


@dataclass
class FieldSettings:
    field: str = "speed"
    energy: float | None = 0.999
    n_modes: int | None = None
    regressor: ScalarSettings = dc_field(default_factory=ScalarSettings)
    level: int | None = 0  # for FE-mass weights; None -> Euclidean


def fit_scalars(
    ds: Dataset,
    outputs: list[str],
    settings: ScalarSettings | None = None,
    inputs: list[str] | None = None,
    space: ParameterSpace | None = None,
) -> SurrogateRecord:
    s = settings or ScalarSettings()
    inputs = inputs or varying_inputs(ds)
    lo, hi = _bounds(ds, inputs, space)
    models, n = {}, 0
    for o in outputs:
        X, y = _xy(ds, inputs, o)
        models[o] = make_regressor(s, lo, hi).fit(X, y)
        n = len(y)
    return SurrogateRecord("scalar", inputs, s, models, lo, hi, n)


def hyper_table(rec: SurrogateRecord) -> list[dict[str, Any]]:
    """Rows of fitted hyperparameters: GP length-scales / nugget, PCE degree and n terms."""
    rows: list[dict[str, Any]] = []
    for o, m in rec.models.items():
        if isinstance(m, GaussianProcess):
            ls = np.atleast_2d(m.lengthscales_)
            tau = [float(g.tau) for g in m.models_]
            for j, name in enumerate(rec.inputs if ls.shape[-1] == len(rec.inputs) else ["(iso)"]):
                rows.append({"output": o, "item": f"lengthscale[{name}]", "value": float(ls[0, j])})
            rows.append({"output": o, "item": "nugget", "value": tau[0]})
        elif isinstance(m, BoxPCE):
            rows.append({"output": o, "item": "degree", "value": m.degree_})
            rows.append({"output": o, "item": "n_terms", "value": m.n_terms_})
        elif isinstance(m, LinearRegression):
            rows.append({"output": o, "item": "n_features", "value": len(m.coef_)})
    return rows


# ----------------------------------------------------------------------------------------------
# scalar validation
# ----------------------------------------------------------------------------------------------
def validate_scalars(
    ds: Dataset,
    outputs: list[str],
    settings: ScalarSettings | None = None,
    inputs: list[str] | None = None,
    k: int | str = 5,
    seed: int = 0,
    test: Dataset | None = None,
    space: ParameterSpace | None = None,
) -> dict[str, dict[str, Any]]:
    """K-fold CV (or a separate test dataset) per output: q2, rmse, coverage68/95, y, mean, std,
    z (standardised residuals)."""
    s = settings or ScalarSettings()
    inputs = inputs or varying_inputs(ds)
    lo, hi = _bounds(ds, inputs, space)
    out: dict[str, dict[str, Any]] = {}
    for o in outputs:
        X, y = _xy(ds, inputs, o)
        factory = lambda: make_regressor(s, lo, hi)  # noqa: E731
        if test is None:
            cv = cross_validate(factory, X, y, k=k, seed=seed)
            mu, sd = cv["mean"][:, 0], cv["std"][:, 0]
            yt = y
        else:
            Xt, yt = _xy(test, inputs, o)
            mu, sd = factory().fit(X, y).predict(Xt, return_std=True)
        sd = np.where(sd > 0, sd, np.finfo(float).tiny)
        out[o] = {
            "q2": float(q2(yt, mu)),
            "rmse": float(rmse(yt, mu)),
            "coverage68": float(coverage(yt, mu, sd, 0.68)),
            "coverage95": float(coverage(yt, mu, sd, 0.95)),
            "y": yt,
            "mean": mu,
            "std": sd,
            "z": (yt - mu) / sd,
            "source": "test" if test is not None else f"cv-{k}",
        }
    return out


def learning_curve_scalar(
    ds: Dataset,
    output: str,
    settings: ScalarSettings | None = None,
    inputs: list[str] | None = None,
    sizes: list[int] | None = None,
    n_rep: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    s = settings or ScalarSettings()
    inputs = inputs or varying_inputs(ds)
    X, y = _xy(ds, inputs, output)
    lo, hi = X.min(0), X.max(0)
    n = len(y)
    if sizes is None:
        sizes = sorted({int(v) for v in np.linspace(max(4, X.shape[1] + 2), n - 2, 5)})
    return learning_curve(lambda: make_regressor(s, lo, hi), X, y, sizes, n_rep, seed)


def predict_scalars(
    rec: SurrogateRecord, x: dict[str, float] | np.ndarray, level: float = 0.95
) -> dict[str, dict[str, float]]:
    """Prediction at one point: {output: {mean, std, lo, hi}}."""
    if isinstance(x, dict):
        x = np.array([x[n] for n in rec.inputs], float)
    x = np.asarray(x, float).reshape(1, -1)
    z = float(norm.ppf(0.5 + 0.5 * level))
    out = {}
    for o, m in rec.models.items():
        mu, sd = m.predict(x, return_std=True)
        mu, sd = float(np.ravel(mu)[0]), float(np.ravel(sd)[0])
        out[o] = {"mean": mu, "std": sd, "lo": mu - z * sd, "hi": mu + z * sd}
    return out


# ----------------------------------------------------------------------------------------------
# field surrogates
# ----------------------------------------------------------------------------------------------
def field_weights(level: int | None, name: str):
    if level is None:
        return None
    from ufe_uq.fields import field_weights as fw

    return fw(level, name)


def _field_factory(fs: FieldSettings, lo, hi, W):
    return lambda: FieldSurrogate(
        WeightedPOD(W),
        lambda: make_regressor(fs.regressor, lo, hi),
        n_modes=fs.n_modes,
        energy=None if fs.n_modes else fs.energy,
    )


def fit_field(
    ds: Dataset,
    fs: FieldSettings,
    inputs: list[str] | None = None,
    space: ParameterSpace | None = None,
    weights: Any = "auto",
) -> SurrogateRecord:
    """Weighted POD + one regressor per retained mode. ``weights="auto"``: FE mass from
    ``ufe_uq`` at ``fs.level`` (None -> Euclidean); a matrix may be passed (tests)."""
    inputs = inputs or varying_inputs(ds)
    X, F = _xy(ds, inputs, fs.field, "field")
    lo, hi = _bounds(ds, inputs, space)
    W = field_weights(fs.level, fs.field) if isinstance(weights, str) else weights
    model = _field_factory(fs, lo, hi, W)().fit(X, F)
    return SurrogateRecord(
        "field", inputs, fs.regressor, {fs.field: model}, lo, hi, len(X), fs.field, fs.level, fs
    )


def pod_energy(rec: SurrogateRecord) -> dict[str, Any]:
    """Eigenvalues, cumulative energy fraction and the retained number of modes."""
    red = rec.models[rec.field_name].reducer_
    lam = red.eigenvalues_
    return {
        "eigenvalues": lam,
        "cumulative": red.explained_energy_ratio_,
        "n_modes": int(red.n_modes_),
        "explained": float(red.explained_energy),
    }


def validate_field(
    ds: Dataset,
    fs: FieldSettings,
    inputs: list[str] | None = None,
    k: int = 5,
    seed: int = 0,
    space: ParameterSpace | None = None,
    weights: Any = "auto",
) -> dict[str, Any]:
    """CV of a field surrogate: Q2_W (FE-mass norm), W-RMSE, coverage, per-sample relative field
    error (W-norm) and the per-node RMS error map."""
    inputs = inputs or varying_inputs(ds)
    X, F = _xy(ds, inputs, fs.field, "field")
    lo, hi = _bounds(ds, inputs, space)
    W = field_weights(fs.level, fs.field) if isinstance(weights, str) else weights
    cv = cross_validate_field(_field_factory(fs, lo, hi, W), X, F, W, k=k, seed=seed)
    pod = WeightedPOD(W)
    E = F - cv["mean"]
    err = pod.wnorm2(E)
    scale = float(np.sqrt(pod.wnorm2(F - F.mean(0)).mean()))
    cv["err_w"] = np.sqrt(err) / (scale if scale > 0 else 1.0)  # per-sample relative error
    cv["err_node_rms"] = np.sqrt((E**2).mean(0))
    cv["abs_err"] = np.abs(E)
    cv["F"] = F
    return cv


def predict_field(rec: SurrogateRecord, x: dict[str, float] | np.ndarray) -> dict[str, np.ndarray]:
    """Field mean and std at one point (std excludes the POD truncation error)."""
    if isinstance(x, dict):
        x = np.array([x[n] for n in rec.inputs], float)
    m = rec.models[rec.field_name]
    mu, sd = m.predict(np.asarray(x, float).reshape(1, -1), return_std=True)
    return {"mean": mu[0], "std": sd[0]}


def pod_modes(rec: SurrogateRecord) -> np.ndarray:
    """Retained modes (m, k)."""
    return rec.models[rec.field_name].reducer_.modes_


def field_triangulation(level: int, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Nodes (m, 2) and triangles (nt', 3) for plotting a field of the reference mesh: P1 fields use
    the mesh triangles, P2 fields the four-way subdivision of each P2 element (local edge-midpoint
    nodes 3, 4, 5 sit opposite vertices 0, 1, 2)."""
    from ufe_uq.fields import field_kind, reference_spaces

    V, Q = reference_spaces(level)
    if field_kind(name) == "P1":
        return np.asarray(Q.nodes), np.asarray(Q.dofs)
    d = V.dofs
    sub = np.concatenate(
        [d[:, [0, 5, 4]], d[:, [1, 3, 5]], d[:, [2, 4, 3]], d[:, [3, 4, 5]]], axis=0
    )
    return np.asarray(V.nodes), sub


# ----------------------------------------------------------------------------------------------
# sensitivity
# ----------------------------------------------------------------------------------------------
def sobol_on_surrogate(
    rec: SurrogateRecord,
    output: str,
    n: int = 512,
    seed: int = 0,
    n_boot: int = 100,
    space: ParameterSpace | None = None,
) -> sens.SobolResult:
    """Sobol first/total indices with bootstrap CIs, evaluated on the surrogate mean
    (n (d + 2) cheap evaluations). ``space`` (matching rec.inputs) overrides the uniform box."""
    sp = space or rec.space()
    if rec.kind == "field":
        raise ValueError("use field_sobol_map for field surrogates")
    m = rec.models[output]
    return sens.sobol_indices(
        lambda X: np.asarray(m.predict(X)).ravel(), sp.from_unit, sp.dim, n, seed, n_boot
    )


def field_sobol_map(
    rec: SurrogateRecord, n: int = 128, seed: int = 0, space: ParameterSpace | None = None
) -> dict[str, np.ndarray]:
    """Per-node first / total Sobol indices of the field surrogate mean: arrays (d, m)."""
    sp = space or rec.space()
    m = rec.models[rec.field_name]
    res = sens.sobol_indices(lambda X: m.predict(X), sp.from_unit, sp.dim, n, seed, n_boot=2)
    return {"S": np.clip(res.S, 0, 1), "ST": np.clip(res.ST, 0, 1), "inputs": rec.inputs}


def morris_from_dataset(
    ds: Dataset,
    output: str,
    r: int,
    space: ParameterSpace | None = None,
    n_boot: int = 100,
    seed: int = 0,
) -> tuple[list[str], sens.MorrisResult]:
    """Morris statistics from a dataset in Morris run order (r (d+1) rows; see
    ``campaign.generate_design``); varying columns are those with non-fixed role in ``space``."""
    space = space or space_from_dataset(ds)
    var = [p.name for p in space.params if p.role != "fixed"]
    sub = ParameterSpace([space[v] for v in var])
    d = len(var)
    if len(ds) != r * (d + 1):
        raise ValueError(f"expected {r * (d + 1)} rows (r (d+1)), got {len(ds)}")
    X = ds.X[:, [ds.param_names.index(v) for v in var]]
    U = sub.to_unit(X).reshape(r, d + 1, d)
    Y = ds.scalars[output].reshape(r, d + 1)
    return var, sens.morris_indices(U, Y, n_boot=n_boot, seed=seed)


def space_from_dataset(ds: Dataset) -> ParameterSpace:
    """Uniform box over the min/max of every varying column (fallback when no space is known)."""
    names = varying_inputs(ds)
    lo, hi = _bounds(ds, names, None)
    return ParameterSpace(
        [Parameter(n, Uniform(float(a), float(b))) for n, a, b in zip(names, lo, hi, strict=True)]
    )


def save_surrogate(rec: SurrogateRecord, path: str | Path) -> Path:
    """Pickle a fitted surrogate record (own data only; load only files you created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(rec, f)
    return path


def load_surrogate(path: str | Path) -> SurrogateRecord:
    with Path(path).open("rb") as f:
        return pickle.load(f)  # noqa: S301 - project files written by save_surrogate
