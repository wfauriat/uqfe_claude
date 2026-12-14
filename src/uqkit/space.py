"""Marginal distributions, parameters with roles, and the (independent) parameter space.

Every marginal maps to the canonical unit interval through its CDF; a :class:`ParameterSpace`
therefore maps physical points to the unit hypercube ``[0, 1]^d`` and back (independent marginals,
isoprobabilistic / Rosenblatt transform for independent variables).

The ``germ`` attribute is meant for polynomial chaos (Xiu & Karniadakis 2002, Wiener-Askey
scheme): ``("legendre", (shift, scale))`` for Uniform, ``("hermite", (shift, scale))`` for Normal,
with standardised germ ``xi = (x - shift) / scale``; ``None`` otherwise (use the unit cube).
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
from scipy import stats

ArrayLike = Any
_EPS = 1e-300


class Distribution:
    """Base class of a univariate marginal."""

    kind: ClassVar[str] = ""
    _registry: ClassVar[dict[str, type[Distribution]]] = {}
    _fields: ClassVar[tuple[str, ...]] = ()

    def __init_subclass__(cls, **kw: Any) -> None:
        super().__init_subclass__(**kw)
        if cls.kind:
            Distribution._registry[cls.kind] = cls

    # -- to override ---------------------------------------------------------------------
    def _rv(self) -> Any:
        raise NotImplementedError

    @property
    def germ(self) -> tuple[str, tuple[float, float]] | None:
        return None

    # -- generic via scipy frozen rv ------------------------------------------------------
    def pdf(self, x: ArrayLike) -> np.ndarray:
        return np.asarray(self._rv().pdf(np.asarray(x, float)))

    def logpdf(self, x: ArrayLike) -> np.ndarray:
        return np.asarray(self._rv().logpdf(np.asarray(x, float)))

    def cdf(self, x: ArrayLike) -> np.ndarray:
        return np.asarray(self._rv().cdf(np.asarray(x, float)))

    def ppf(self, u: ArrayLike) -> np.ndarray:
        return np.asarray(self._rv().ppf(np.asarray(u, float)))

    def unit(self, x: ArrayLike) -> np.ndarray:
        """Map to the unit interval (the CDF; Dirac overrides with 0.5)."""
        return self.cdf(x)

    def sample(self, n: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        return self.ppf(rng.random(n))

    @property
    def mean(self) -> float:
        return float(self._rv().mean())

    @property
    def std(self) -> float:
        return float(self._rv().std())

    @property
    def support(self) -> tuple[float, float]:
        lo, hi = self._rv().support()
        return float(lo), float(hi)

    # -- serialisation --------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind}
        d.update({f: float(getattr(self, f)) for f in self._fields})
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Distribution:
        d = dict(d)
        kind = d.pop("kind")
        return Distribution._registry[kind](**d)

    def __repr__(self) -> str:
        args = ", ".join(f"{f}={getattr(self, f)!r}" for f in self._fields)
        return f"{type(self).__name__}({args})"

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and self.to_dict() == other.to_dict()  # type: ignore[attr-defined]

    def __hash__(self) -> int:
        return hash(tuple(sorted(self.to_dict().items())))


class Uniform(Distribution):
    kind = "uniform"
    _fields = ("lo", "hi")

    def __init__(self, lo: float, hi: float) -> None:
        if not hi > lo:
            raise ValueError("Uniform requires hi > lo")
        self.lo, self.hi = float(lo), float(hi)

    def _rv(self) -> Any:
        return stats.uniform(self.lo, self.hi - self.lo)

    @property
    def germ(self) -> tuple[str, tuple[float, float]]:
        return "legendre", (0.5 * (self.lo + self.hi), 0.5 * (self.hi - self.lo))


class Normal(Distribution):
    kind = "normal"
    _fields = ("mu", "sigma")

    def __init__(self, mu: float, sigma: float) -> None:
        if not sigma > 0:
            raise ValueError("Normal requires sigma > 0")
        self.mu, self.sigma = float(mu), float(sigma)

    def _rv(self) -> Any:
        return stats.norm(self.mu, self.sigma)

    @property
    def germ(self) -> tuple[str, tuple[float, float]]:
        return "hermite", (self.mu, self.sigma)


class TruncatedNormal(Distribution):
    kind = "truncnormal"
    _fields = ("mu", "sigma", "lo", "hi")

    def __init__(self, mu: float, sigma: float, lo: float, hi: float) -> None:
        if not sigma > 0 or not hi > lo:
            raise ValueError("TruncatedNormal requires sigma > 0 and hi > lo")
        self.mu, self.sigma, self.lo, self.hi = float(mu), float(sigma), float(lo), float(hi)

    def _rv(self) -> Any:
        a, b = (self.lo - self.mu) / self.sigma, (self.hi - self.mu) / self.sigma
        return stats.truncnorm(a, b, loc=self.mu, scale=self.sigma)


class LogUniform(Distribution):
    """log(X) ~ Uniform(log lo, log hi) with 0 < lo < hi."""

    kind = "loguniform"
    _fields = ("lo", "hi")

    def __init__(self, lo: float, hi: float) -> None:
        if not (0 < lo < hi):
            raise ValueError("LogUniform requires 0 < lo < hi")
        self.lo, self.hi = float(lo), float(hi)
        self._ll, self._lh = math.log(self.lo), math.log(self.hi)

    def _rv(self) -> Any:
        return stats.loguniform(self.lo, self.hi)

    def ppf(self, u: ArrayLike) -> np.ndarray:
        u = np.asarray(u, float)
        return np.exp(self._ll + u * (self._lh - self._ll))

    def cdf(self, x: ArrayLike) -> np.ndarray:
        x = np.asarray(x, float)
        with np.errstate(divide="ignore", invalid="ignore"):
            v = (np.log(x) - self._ll) / (self._lh - self._ll)
        return np.clip(np.where(x > 0, v, 0.0), 0.0, 1.0)


class LogNormal(Distribution):
    """log(X) ~ Normal(mu_log, sigma_log)."""

    kind = "lognormal"
    _fields = ("mu_log", "sigma_log")

    def __init__(self, mu_log: float, sigma_log: float) -> None:
        if not sigma_log > 0:
            raise ValueError("LogNormal requires sigma_log > 0")
        self.mu_log, self.sigma_log = float(mu_log), float(sigma_log)

    def _rv(self) -> Any:
        return stats.lognorm(s=self.sigma_log, scale=math.exp(self.mu_log))


class Beta(Distribution):
    """Beta(alpha, beta) scaled to [lo, hi] (defaults to [0, 1])."""

    kind = "beta"
    _fields = ("alpha", "beta", "lo", "hi")

    def __init__(self, alpha: float, beta: float, lo: float = 0.0, hi: float = 1.0) -> None:
        if not (alpha > 0 and beta > 0 and hi > lo):
            raise ValueError("Beta requires alpha, beta > 0 and hi > lo")
        self.alpha, self.beta, self.lo, self.hi = float(alpha), float(beta), float(lo), float(hi)

    def _rv(self) -> Any:
        return stats.beta(self.alpha, self.beta, loc=self.lo, scale=self.hi - self.lo)


class Dirac(Distribution):
    """Point mass; used for fixed parameters."""

    kind = "dirac"
    _fields = ("value",)

    def __init__(self, value: float) -> None:
        self.value = float(value)

    def pdf(self, x: ArrayLike) -> np.ndarray:
        return np.where(np.asarray(x, float) == self.value, np.inf, 0.0)

    def logpdf(self, x: ArrayLike) -> np.ndarray:
        return np.where(np.asarray(x, float) == self.value, 0.0, -np.inf)

    def cdf(self, x: ArrayLike) -> np.ndarray:
        return (np.asarray(x, float) >= self.value).astype(float)

    def unit(self, x: ArrayLike) -> np.ndarray:
        return np.full(np.shape(x), 0.5)

    def ppf(self, u: ArrayLike) -> np.ndarray:
        return np.full(np.shape(u), self.value)

    def sample(self, n: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
        return np.full(n, self.value)

    @property
    def mean(self) -> float:
        return self.value

    @property
    def std(self) -> float:
        return 0.0

    @property
    def support(self) -> tuple[float, float]:
        return self.value, self.value


_ROLES = ("uncertain", "design", "calibrated", "fixed")


class Parameter:
    """A named model parameter with a marginal distribution and a role."""

    def __init__(
        self,
        name: str,
        dist: Distribution | float,
        role: str = "uncertain",
        unit: str = "",
        description: str = "",
    ) -> None:
        if role not in _ROLES:
            raise ValueError(f"role must be one of {_ROLES}")
        if not isinstance(dist, Distribution):
            dist = Dirac(float(dist))
        if role == "fixed" and not isinstance(dist, Dirac):
            dist = Dirac(dist.mean)
        self.name, self.dist, self.role = name, dist, role
        self.unit, self.description = unit, description

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dist": self.dist.to_dict(),
            "role": self.role,
            "unit": self.unit,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Parameter:
        return cls(
            d["name"], Distribution.from_dict(d["dist"]), d["role"], d["unit"], d["description"]
        )

    def __repr__(self) -> str:
        return f"Parameter({self.name!r}, {self.dist!r}, role={self.role!r})"


class ParameterSpace:
    """Ordered collection of parameters with independent marginals."""

    def __init__(self, params: list[Parameter]) -> None:
        names = [p.name for p in params]
        if len(set(names)) != len(names):
            raise ValueError("duplicate parameter names")
        self.params = list(params)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.params]

    @property
    def dim(self) -> int:
        return len(self.params)

    def __len__(self) -> int:
        return self.dim

    def __getitem__(self, name: str) -> Parameter:
        return self.params[self.names.index(name)]

    def subset(self, roles: str | tuple[str, ...] | list[str]) -> ParameterSpace:
        roles = (roles,) if isinstance(roles, str) else tuple(roles)
        return ParameterSpace([p for p in self.params if p.role in roles])

    def to_unit(self, X: ArrayLike) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return np.column_stack([p.dist.unit(X[:, i]) for i, p in enumerate(self.params)])

    def from_unit(self, U: ArrayLike) -> np.ndarray:
        U = np.atleast_2d(np.asarray(U, float))
        return np.column_stack([p.dist.ppf(U[:, i]) for i, p in enumerate(self.params)])

    def sample(self, n: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
        rng = np.random.default_rng(rng)
        return self.from_unit(rng.random((n, self.dim)))

    def logpdf(self, X: ArrayLike) -> np.ndarray:
        """Joint log-density (independent marginals); Dirac columns contribute 0 at the value."""
        X = np.atleast_2d(np.asarray(X, float))
        return np.sum([p.dist.logpdf(X[:, i]) for i, p in enumerate(self.params)], axis=0)

    def nominal(self) -> dict[str, float]:
        """Nominal values: the Dirac value for fixed parameters, else the distribution mean."""
        return {p.name: float(p.dist.mean) for p in self.params}

    def nominal_array(self) -> np.ndarray:
        return np.array([p.dist.mean for p in self.params], float)

    def as_dicts(self, X: ArrayLike) -> list[dict[str, float]]:
        """Rows of X (columns = this space's parameters) -> dicts; fixed ones take their value."""
        X = np.atleast_2d(np.asarray(X, float))
        out = []
        for row in X:
            d = {}
            for v, p in zip(row, self.params, strict=True):
                d[p.name] = float(p.dist.value) if p.role == "fixed" else float(v)  # type: ignore[attr-defined]
            out.append(d)
        return out

    def bounds(self, q: float = 1e-3) -> np.ndarray:
        """(d, 2) array: finite support bounds, else the ``q`` and ``1-q`` quantiles."""
        b = np.empty((self.dim, 2))
        for i, p in enumerate(self.params):
            lo, hi = p.dist.support
            if not np.isfinite(lo):
                lo = float(p.dist.ppf(q))
            if not np.isfinite(hi):
                hi = float(p.dist.ppf(1 - q))
            b[i] = lo, hi
        return b

    def to_dict(self) -> dict[str, Any]:
        return {"params": [p.to_dict() for p in self.params]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ParameterSpace:
        return cls([Parameter.from_dict(p) for p in d["params"]])

    def __repr__(self) -> str:
        return f"ParameterSpace({self.params!r})"


__all__ = [
    "Beta",
    "Dirac",
    "Distribution",
    "LogNormal",
    "LogUniform",
    "Normal",
    "Parameter",
    "ParameterSpace",
    "TruncatedNormal",
    "Uniform",
]
