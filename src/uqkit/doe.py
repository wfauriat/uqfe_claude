"""Designs of experiments, all deterministic given ``seed``.

Each sampler returns physical ``X`` (n, d), or ``(X, U)`` with the unit-cube points when
``return_unit=True``.

Sources
* Latin hypercube: McKay, Beckman & Conover (1979), Technometrics 21(2); maximin by random
  restarts (Johnson, Moore & Ylvisaker 1990).
* Sobol' sequence: scrambled, via ``scipy.stats.qmc`` (Owen 1995); balance needs n = 2^m.
* Saltelli design: Saltelli et al. (2010), Comput. Phys. Commun. 181, 259-270; A, B and the
  radial matrices AB_i (A with column i taken from B); N (d + 2) model runs.
* Morris trajectories: Morris (1991), Technometrics 33(2), 161-174; step
  Delta = p / (2 (p - 1)); spread-maximising selection from Campolongo, Cariboni & Saltelli
  (2007), Environ. Model. Softw. 22, 1509-1518 (greedy forward selection on the distance
  D_ab = sum_ij ||a_i - b_j||).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.stats import qmc

from .space import ParameterSpace


def _ret(space: ParameterSpace, U: np.ndarray, return_unit: bool):
    X = space.from_unit(U)
    return (X, U) if return_unit else X


def monte_carlo(space: ParameterSpace, n: int, seed: int = 0, return_unit: bool = False):
    """Plain Monte Carlo sample."""
    U = np.random.default_rng(seed).random((n, space.dim))
    return _ret(space, U, return_unit)


def _lhs_unit(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    perms = np.argsort(rng.random((d, n)), axis=1).T  # (n, d) random permutations per column
    return (perms + rng.random((n, d))) / n


def latin_hypercube(
    space: ParameterSpace,
    n: int,
    seed: int = 0,
    n_restarts: int = 1,
    return_unit: bool = False,
):
    """Latin hypercube: one point in each 1/n stratum per dimension; with ``n_restarts > 1`` the
    design with the largest minimum pairwise distance (maximin) is kept."""
    rng = np.random.default_rng(seed)
    best, best_score = None, -np.inf
    for _ in range(max(1, n_restarts)):
        U = _lhs_unit(n, space.dim, rng)
        if n_restarts <= 1 or n < 2:
            best = U
            break
        score = pdist(U).min()
        if score > best_score:
            best, best_score = U, score
    return _ret(space, best, return_unit)


def sobol_sequence(space: ParameterSpace, n: int, seed: int = 0, return_unit: bool = False):
    """Scrambled Sobol' points; warns when n is not a power of two (balance is lost)."""
    if n < 1 or (n & (n - 1)) != 0:
        warnings.warn(
            f"n={n} is not a power of two: Sobol' balance properties are lost", stacklevel=2
        )
    sob = qmc.Sobol(space.dim, scramble=True, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        U = sob.random(n)
    return _ret(space, U, return_unit)


@dataclass
class SaltelliDesign:
    """A, B (n, d) and AB (d, n, d) with AB[i] = A with column i from B; physical and unit."""

    A: np.ndarray
    B: np.ndarray
    AB: np.ndarray
    UA: np.ndarray
    UB: np.ndarray
    UAB: np.ndarray

    @property
    def n(self) -> int:
        return self.A.shape[0]

    @property
    def d(self) -> int:
        return self.A.shape[1]

    def stack(self) -> np.ndarray:
        """All rows in one batch, order [A; B; AB_1; ...; AB_d], shape (n (d + 2), d)."""
        return np.vstack([self.A, self.B, *self.AB])

    def unstack(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split outputs (n (d+2),) or (n (d+2), k) into yA, yB (n, ...) and yAB (d, n, ...)."""
        y = np.asarray(y)
        n, d = self.n, self.d
        if y.shape[0] != n * (d + 2):
            raise ValueError("y has wrong length")
        rest = y.shape[1:]
        return y[:n], y[n : 2 * n], y[2 * n :].reshape((d, n, *rest))


def saltelli_design(space: ParameterSpace, n: int, seed: int = 0) -> SaltelliDesign:
    """Saltelli (2010) design from one scrambled Sobol' sequence in 2d dimensions
    (first d columns -> A, last d -> B)."""
    d = space.dim
    sob = qmc.Sobol(2 * d, scramble=True, seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if n > 0 and (n & (n - 1)) == 0:
            S = sob.random_base2(int(np.log2(n)))
        else:
            warnings.simplefilter("default")
            warnings.warn(f"n={n} is not a power of two: Sobol' balance is lost", stacklevel=2)
            S = sob.random(n)
    UA, UB = S[:, :d], S[:, d:]
    UAB = np.repeat(UA[None], d, axis=0)
    for i in range(d):
        UAB[i][:, i] = UB[:, i]
    A, B = space.from_unit(UA), space.from_unit(UB)
    AB = np.stack([space.from_unit(UAB[i]) for i in range(d)])
    return SaltelliDesign(A, B, AB, UA, UB, UAB)


@dataclass
class MorrisDesign:
    """Trajectories in unit (U) and physical (X) coordinates, shape (r, d+1, d).

    ``factor[t, k]``: index of the factor changed at step k of trajectory t;
    ``delta[t, k]``: signed step in unit coordinates (+-Delta)."""

    U: np.ndarray
    X: np.ndarray
    factor: np.ndarray
    delta: np.ndarray
    levels: int

    def stack(self) -> np.ndarray:
        """Flat physical points (r (d+1), d)."""
        return self.X.reshape(-1, self.X.shape[-1])

    def unstack(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y)
        r, dp1, _ = self.X.shape
        return y.reshape((r, dp1, *y.shape[1:]))


def _morris_trajectories(r: int, d: int, levels: int, rng: np.random.Generator):
    p = levels
    delta = p / (2.0 * (p - 1))
    grid = np.arange(p) / (p - 1)
    U = np.empty((r, d + 1, d))
    factor = np.empty((r, d), dtype=int)
    step = np.empty((r, d))
    for t in range(r):
        x = rng.choice(grid, size=d)
        order = rng.permutation(d)
        U[t, 0] = x
        for k, j in enumerate(order):
            up, down = x[j] + delta <= 1 + 1e-12, x[j] - delta >= -1e-12
            if up and down:
                s = rng.choice([-1.0, 1.0])
            else:
                s = 1.0 if up else -1.0
            x = x.copy()
            x[j] = np.clip(x[j] + s * delta, 0.0, 1.0)
            U[t, k + 1] = x
            factor[t, k] = j
            step[t, k] = s * delta
    return U, factor, step


def _spread(U: np.ndarray, sel: list[int], D: np.ndarray) -> float:
    idx = np.array(sel)
    return float(np.sum(D[np.ix_(idx, idx)] ** 2))


def morris_design(
    space: ParameterSpace,
    r: int,
    levels: int = 4,
    seed: int = 0,
    n_candidates: int | None = None,
) -> MorrisDesign:
    """Morris (1991) elementary-effect trajectories (r, d+1, d); with ``n_candidates > r`` the
    ``r`` most spread trajectories are kept (Campolongo et al. 2007, greedy)."""
    d = space.dim
    rng = np.random.default_rng(seed)
    nc = max(r, n_candidates or r)
    U, factor, step = _morris_trajectories(nc, d, levels, rng)
    if nc > r:
        D = np.zeros((nc, nc))
        for a in range(nc):
            for b in range(a + 1, nc):
                D[a, b] = D[b, a] = cdist(U[a], U[b]).sum()
        a0, b0 = np.unravel_index(np.argmax(D), D.shape)
        sel = [int(a0), int(b0)][: max(r, 1)] if r >= 2 else [int(a0)]
        while len(sel) < r:
            rest = [i for i in range(nc) if i not in sel]
            scores = [_spread(U, [*sel, i], D) for i in rest]
            sel.append(rest[int(np.argmax(scores))])
        sel = sorted(sel)
        U, factor, step = U[sel], factor[sel], step[sel]
    X = space.from_unit(U.reshape(-1, d)).reshape(U.shape)
    return MorrisDesign(U, X, factor, step, levels)
