"""Unsteady incompressible Navier-Stokes: BDF2 / semi-implicit (Oseen) step, Taylor-Hood P2/P1.

Scheme (constant step ``dt``)::

    (a0 M + nu A + C(u*)) u^{n+1} + B^T p^{n+1} = M (b1 u^n + b2 u^{n-1}) / dt + f^{n+1}
    B u^{n+1} = 0

with BDF2 coefficients ``a0 = 3/(2 dt)``, ``(b1, b2) = (2, -1/2)`` and the convection field
linearised by second-order extrapolation ``u* = 2 u^n - u^{n-1}`` (Baker 1976; Hairer-Wanner,
Solving ODEs II, BDF2). The first step is BDF1 (``a0 = 1/dt``, ``u* = u^n``): its O(dt^2) local
error leaves the global order at two. Convective (non-skew) form with the "do-nothing" natural
condition ``nu du/dn - p n = 0`` on every tag without Dirichlet data (Gresho & Sani, 1998).

Linear algebra per step (one linear solve). Dirichlet dofs are imposed by symmetric
row/column elimination that keeps the matrix size and sparsity pattern fixed. Solver modes:

* ``"lu"``: fresh sparse LU (SuperLU) every step;
* ``"gmres"``: GMRES preconditioned by an LU factorisation of the system matrix of an earlier
  step; the LU is refreshed on a *fixed schedule* (every ``refactor_every`` steps, plus at step 1
  when BDF2 starts) and whenever GMRES fails. A fixed schedule keeps a run restarted from a
  checkpoint (taken at a multiple of ``refactor_every``) bit-identical with the uninterrupted one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ufe.fem import assembly, norms
from ufe.fem.space import P1Space, P2Space

# g(x, y, t) -> (gx, gy) velocity Dirichlet data
BCFn = Callable[[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray]]
# f(x, y, t) -> (fx, fy) body force
ForceFn = Callable[[np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray]]


class DivergedError(RuntimeError):
    """Blow-up (NaN/inf, velocity bound exceeded) or linear-solver failure at time ``t``."""

    def __init__(self, t: float, step: int, reason: str):
        super().__init__(f"diverged at t={t:.6g} (step {step}): {reason}")
        self.t, self.step, self.reason = t, step, reason


@dataclass
class State:
    """Time-stepping state: ``u``, ``uprev`` (stacked P2 dofs), ``p`` (P1), time and step count."""

    u: np.ndarray
    uprev: np.ndarray
    p: np.ndarray
    t: float
    step: int  # number of completed steps


@dataclass
class StepStats:
    """Accumulated cost counters of a stepper."""

    n_steps: int = 0
    n_factor: int = 0
    n_gmres_iter: int = 0
    n_fallback: int = 0
    t_assemble: float = 0.0
    t_factor: float = 0.0
    t_solve: float = 0.0
    extra: dict = field(default_factory=dict)


class UnsteadyNS:
    """Semi-implicit BDF2 Navier-Stokes stepper on a fixed Taylor-Hood space pair."""

    def __init__(
        self,
        V: P2Space,
        Q: P1Space,
        nu: float,
        dt: float,
        dirichlet: Mapping[str, BCFn],
        forcing: ForceFn | None = None,
        time_dependent_bc: bool = False,
        solver: str = "gmres",
        refactor_every: int = 20,
        gmres_rtol: float = 1e-8,
        gmres_m: int = 20,
        permc_spec: str = "COLAMD",
        refresh_iters: int = 6,
        u_bound: float = np.inf,
        degree: int = 8,
    ):
        import time

        self._time = time.process_time
        self.V, self.Q, self.nu, self.dt = V, Q, float(nu), float(dt)
        self.dirichlet, self.forcing = dict(dirichlet), forcing
        self.time_dependent_bc = time_dependent_bc
        self.solver = solver
        self.refactor_every = int(refactor_every)
        self.gmres_rtol = gmres_rtol
        self.permc_spec = permc_spec  # COLAMD is robust; MMD_AT_PLUS_A can be 2x faster/can blow up
        self.gmres_m, self.refresh_iters = int(gmres_m), int(refresh_iters)
        self._last_iters = 0
        self.u_bound = u_bound
        self.N, self.nq = V.ndofs, Q.ndofs
        N, nq = self.N, self.nq
        self.M = assembly.mass(V, degree=degree)
        self.A = assembly.stiffness(V, coef=nu, degree=degree)
        B = assembly.divergence(V, Q, degree=degree)
        self.Bx, self.By = B[:, :N].tocsr(), B[:, N:].tocsr()
        self.BxT, self.ByT = self.Bx.T.tocsr(), self.By.T.tocsr()
        self.conv = assembly.ConvectionAssembler(V)
        self.pinned = set(self.dirichlet) >= set(V.mesh.tag_names)
        # Dirichlet dof sets (tag order fixed -> deterministic)
        self.bdofs = {tag: V.boundary_dofs(tag) for tag in self.dirichlet}
        dofs = [np.concatenate([bd, N + bd]) for bd in self.bdofs.values()]
        if self.pinned:
            dofs.append(np.array([2 * N]))
        self.dir_dofs = np.unique(np.concatenate(dofs))
        n = 2 * N + nq
        self.n = n
        mask = np.zeros(n)
        mask[self.dir_dofs] = 1.0
        self._Df = sp.diags(1.0 - mask).tocsr()
        self._build_template()
        self._g_const: np.ndarray | None = None
        self.stats = StepStats()
        self._lu: spla.SuperLU | None = None
        self._f_const: np.ndarray | None = None

    def _build_template(self) -> None:
        """Fixed global pattern of the saddle-point matrix; per step only ``data`` is refilled."""
        N, n = self.N, self.n
        pat = self.conv.pat
        for X in (self.M, self.A):
            assert np.array_equal(X.indptr, pat.indptr) and np.array_equal(X.indices, pat.indices)
        pr = np.repeat(np.arange(N), np.diff(pat.indptr))
        lab = np.arange(1.0, pat.nnz + 1)
        parts = [(pr, pat.indices, lab), (pr + N, pat.indices + N, lab)]
        for blk, r0, c0 in ((self.BxT, 0, 2 * N), (self.ByT, N, 2 * N), (self.Bx, 2 * N, 0),
                            (self.By, 2 * N, N)):  # fmt: skip
            c = blk.tocoo()
            parts.append((c.row + r0, c.col + c0, c.data))
        parts.append((np.arange(n), np.arange(n), np.zeros(n)))
        rows = np.concatenate([q[0] for q in parts]).astype(np.int64)
        cols = np.concatenate([q[1] for q in parts]).astype(np.int64)
        vals = np.concatenate([q[2] for q in parts])
        is_vel = np.concatenate(
            [np.full(q[0].size, i < 2, dtype=bool) for i, q in enumerate(parts)]
        )
        S = sp.coo_matrix((np.where(is_vel, vals, 0.0), (rows, cols)), shape=(n, n)).tocsr()
        Sb = sp.coo_matrix((np.where(is_vel, 0.0, vals), (rows, cols)), shape=(n, n)).tocsr()
        S.sort_indices()
        Sb.sort_indices()
        assert np.array_equal(S.indices, Sb.indices) and np.array_equal(S.indptr, Sb.indptr)
        r = np.repeat(np.arange(n), np.diff(S.indptr))
        c = S.indices
        vel = (r < 2 * N) & (c < 2 * N)
        self._vel_pos = np.flatnonzero(vel)
        self._vel_lab = np.rint(S.data[self._vel_pos]).astype(np.int64) - 1
        assert self._vel_pos.size == 2 * pat.nnz
        self._data_const = Sb.data.copy()
        self._indptr, self._indices = S.indptr, S.indices
        isd = np.zeros(n, bool)
        isd[self.dir_dofs] = True
        self._elim = isd[r] | isd[c]
        self._diag_pos = np.flatnonzero((r == c) & isd[r])
        P = sp.csr_matrix((np.arange(S.nnz, dtype=float), S.indices, S.indptr), shape=S.shape)
        P = P.tocsc()
        self._csc_perm = P.data.astype(np.int64)
        self._csc_indices, self._csc_indptr = P.indices, P.indptr

    # ------------------------------------------------------------------ boundary / forcing data
    def dirichlet_values(self, t: float) -> np.ndarray:
        """Full-length vector with prescribed values at Dirichlet dofs (zero elsewhere)."""
        if not self.time_dependent_bc and self._g_const is not None:
            return self._g_const
        N = self.N
        g = np.zeros(self.n)
        for tag, fn in self.dirichlet.items():
            bd = self.bdofs[tag]
            gx, gy = fn(self.V.nodes[bd, 0], self.V.nodes[bd, 1], t)
            g[bd] = np.asarray(gx, float) * np.ones(bd.size)
            g[N + bd] = np.asarray(gy, float) * np.ones(bd.size)
        if not self.time_dependent_bc:
            self._g_const = g
        return g

    def _load(self, t: float) -> np.ndarray:
        N = self.N
        f = np.zeros(self.n)
        if self.forcing is not None:
            f[:N] = assembly.load(self.V, lambda x, y: self.forcing(x, y, t)[0], 8)
            f[N : 2 * N] = assembly.load(self.V, lambda x, y: self.forcing(x, y, t)[1], 8)
        return f

    # ----------------------------------------------------------------------------- the step
    def _system(self, ustar: np.ndarray, a0: float) -> sp.csr_matrix:
        kv = a0 * self.M.data + self.A.data + self.conv.convection(ustar).data
        data = self._data_const.copy()
        # velocity entries in both diagonal blocks come in the order of the labels
        data[self._vel_pos] = kv[self._vel_lab]
        return sp.csr_matrix((data, self._indices, self._indptr), shape=(self.n, self.n))

    def _eliminated(self, S: sp.csr_matrix) -> tuple[sp.csr_matrix, sp.csc_matrix]:
        """Dirichlet-eliminated matrix (same pattern) as CSR (matvec) and CSC (for LU)."""
        data = S.data.copy()
        data[self._elim] = 0.0
        data[self._diag_pos] = 1.0
        csr = sp.csr_matrix((data, self._indices, self._indptr), shape=S.shape)
        csc = sp.csc_matrix(
            (data[self._csc_perm], self._csc_indices, self._csc_indptr), shape=S.shape
        )
        return csr, csc

    def _factor(self, Sm: sp.csc_matrix) -> spla.SuperLU:
        t0 = self._time()
        try:
            lu = spla.splu(Sm, permc_spec=self.permc_spec)
        except RuntimeError as exc:  # exactly singular
            raise DivergedError(0.0, -1, f"LU failed: {exc}") from exc
        self.stats.t_factor += self._time() - t0
        self.stats.n_factor += 1
        return lu

    def initial_state(self, u0: np.ndarray, p0: np.ndarray, t0: float = 0.0) -> State:
        return State(u0.copy(), u0.copy(), p0.copy(), float(t0), 0)

    def step(self, s: State) -> State:
        """Advance one step (returns a new ``State``; raises ``DivergedError``)."""
        N, dt = self.N, self.dt
        tn1 = s.t + dt
        first = s.step == 0
        if first:
            a0, ustar, hist = 1.0 / dt, s.u, s.u / dt
        else:
            a0, ustar, hist = 1.5 / dt, 2.0 * s.u - s.uprev, (2.0 * s.u - 0.5 * s.uprev) / dt
        tc = self._time()
        S = self._system(ustar, a0)
        rhs = np.zeros(self.n)
        rhs[:N] = self.M @ hist[:N]
        rhs[N : 2 * N] = self.M @ hist[N:]
        if self.forcing is not None:
            rhs += self._load(tn1)
        g = self.dirichlet_values(tn1)
        rhs = self._Df @ (rhs - S @ g) + g  # g is zero off the Dirichlet dofs
        Sm, Sc = self._eliminated(S)
        if not np.all(np.isfinite(S.data)):
            raise DivergedError(tn1, s.step + 1, "non-finite system matrix")
        self.stats.t_assemble += self._time() - tc
        try:
            x = self._solve(Sm, Sc, rhs, s.step)
        except DivergedError as exc:
            raise DivergedError(tn1, s.step + 1, exc.reason) from None
        u, p = x[: 2 * N], x[2 * N :]
        if self.pinned:
            p = p - norms.integrate(self.Q, p) / norms.integrate(self.Q, np.ones(self.nq))
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(p))):
            raise DivergedError(tn1, s.step + 1, "non-finite values")
        if np.max(np.abs(u)) > self.u_bound:
            raise DivergedError(tn1, s.step + 1, f"|u| exceeded bound {self.u_bound:g}")
        self.stats.n_steps += 1
        return State(u, s.u, p, tn1, s.step + 1)

    def _solve(
        self, Sm: sp.csr_matrix, Sc: sp.csc_matrix, rhs: np.ndarray, step: int
    ) -> np.ndarray:
        t0 = self._time()
        if self.solver == "lu":
            x = self._factor(Sc).solve(rhs)
            self.stats.t_solve += self._time() - t0
            return x
        if (
            self._lu is None
            or step % self.refactor_every == 0
            or step == 1
            or self._last_iters > self.refresh_iters
        ):
            self._lu = self._factor(Sc)
        x = self._gmres(Sm, rhs, self.gmres_m)
        if x is None:  # stale preconditioner too poor: refresh with the current matrix
            self.stats.n_fallback += 1
            self._lu = self._factor(Sc)
            self._last_iters = 0
            x = self._gmres(Sm, rhs, self.gmres_m)
            if x is None:
                x = self._lu.solve(rhs)
        self.stats.t_solve += self._time() - t0
        return x

    def _gmres(self, Sm: sp.csr_matrix, rhs: np.ndarray, m: int = 12) -> np.ndarray | None:
        """Right-preconditioned GMRES(m) (no restart) with the stored LU; None if not converged."""
        lu = self._lu
        assert lu is not None
        bn = np.linalg.norm(rhs)
        if bn == 0.0:
            return np.zeros_like(rhs)
        tol = self.gmres_rtol * bn
        x = lu.solve(rhs)
        r = rhs - Sm @ x
        beta = np.linalg.norm(r)
        self._last_iters = 0
        if beta <= tol:
            return x
        n = rhs.size
        Vb = np.empty((m + 1, n))
        Z = np.empty((m, n))
        Hm = np.zeros((m + 1, m))
        cs, sn = np.zeros(m), np.zeros(m)
        g = np.zeros(m + 1)
        g[0] = beta
        Vb[0] = r / beta
        for j in range(m):
            Z[j] = lu.solve(Vb[j])
            w = Sm @ Z[j]
            for i in range(j + 1):  # modified Gram-Schmidt
                Hm[i, j] = Vb[i] @ w
                w -= Hm[i, j] * Vb[i]
            hn = Hm[j + 1, j] = np.linalg.norm(w)
            for i in range(j):  # apply previous Givens rotations
                t = cs[i] * Hm[i, j] + sn[i] * Hm[i + 1, j]
                Hm[i + 1, j] = -sn[i] * Hm[i, j] + cs[i] * Hm[i + 1, j]
                Hm[i, j] = t
            d = np.hypot(Hm[j, j], Hm[j + 1, j])
            cs[j], sn[j] = Hm[j, j] / d, Hm[j + 1, j] / d
            Hm[j, j], Hm[j + 1, j] = d, 0.0
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]
            self.stats.n_gmres_iter += 1
            self._last_iters = j + 1
            if abs(g[j + 1]) <= tol or j == m - 1:
                y = np.linalg.solve(Hm[: j + 1, : j + 1], g[: j + 1])
                x = x + y @ Z[: j + 1]
                if abs(g[j + 1]) > tol or not np.all(np.isfinite(x)):
                    return None
                return x
            Vb[j + 1] = w / hn
        return None


def taylor_green(nu: float):
    """Exact decaying Taylor-Green vortex on [0,1]^2 (Taylor & Green 1937; Chorin 1968).

    ``u = (-cos(pi x) sin(pi y), sin(pi x) cos(pi y)) e^{-2 pi^2 nu t}``,
    ``p = -(cos(2 pi x) + cos(2 pi y))/4 e^{-4 pi^2 nu t}`` (zero mean on the unit square).
    Returns callables ``(u(x, y, t), p(x, y, t))``.
    """
    pi = np.pi

    def u(x, y, t):
        e = np.exp(-2.0 * pi**2 * nu * t)
        return -np.cos(pi * x) * np.sin(pi * y) * e, np.sin(pi * x) * np.cos(pi * y) * e

    def p(x, y, t):
        return -0.25 * (np.cos(2 * pi * x) + np.cos(2 * pi * y)) * np.exp(-4.0 * pi**2 * nu * t)

    return u, p
