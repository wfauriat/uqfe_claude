"""Steady incompressible Navier-Stokes, Taylor-Hood P2/P1: Picard (Oseen) then Newton.

Unknown ``x = [u_x, u_y, p]``; residual ``F(x) = [nu A u + C(u) u + B^T p - f ; B u]`` with the sign
conventions of ``ufe.fem.assembly`` (``B = -int q div u``). Both iterations are written as
``K(x_k) d = -F(x_k)``, ``x_{k+1} = x_k + d`` with ``K`` the Oseen matrix (Picard, linear
convergence, wide basin) or the exact Jacobian (Newton, quadratic convergence). Start: Stokes
solution; switch to Newton when the relative residual drops below ``switch_tol`` (Elman, Silvester &
Wathen, "Finite Elements and Fast Iterative Solvers", ch. 8). Newton steps use a backtracking
safeguard. Optional viscosity continuation (``continuation`` = larger viscosities solved first).
Dirichlet dofs are eliminated (increments vanish there); tags not in ``dirichlet`` are do-nothing.
When every boundary tag is Dirichlet, one pressure dof is pinned and the pressure is shifted to a
prescribed mean. Sparse direct solves (SuperLU). Non-finite or stalled iterations return
``converged=False`` -- never a NaN solution flagged converged.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ufe.fem import assembly, norms
from ufe.fem.space import P1Space, P2Space
from ufe.ns.stokes import VectorFn


@dataclass
class SteadyResult:
    u: np.ndarray  # stacked [u_x, u_y]
    p: np.ndarray
    converged: bool
    iterations: int  # total nonlinear iterations (Picard + Newton, all continuation stages)
    n_picard: int
    n_newton: int
    residuals: list[float] = field(default_factory=list)  # absolute residual norms, per iterate
    kinds: list[str] = field(default_factory=list)  # "stokes" | "picard" | "newton" per iterate
    message: str = ""


class SteadyNS:
    """Constant operators (A, B, Dirichlet sets) for one (V, Q, dirichlet) problem."""

    def __init__(
        self,
        V: P2Space,
        Q: P1Space,
        dirichlet: Mapping[str, VectorFn],
        degree: int = 6,
        pin_pressure: bool | None = None,
    ):
        self.V, self.Q = V, Q
        N, nq = V.ndofs, Q.ndofs
        self.N, self.nq = N, nq
        self.A0 = assembly.stiffness(V, coef=1.0, degree=degree)
        self.B = assembly.divergence(V, Q, degree=degree)
        self.Bt = self.B.T.tocsr()
        self.conv = assembly.ConvectionAssembler(V, degree)
        dofs, vals = [], []
        for tag, g in dirichlet.items():
            bd = V.boundary_dofs(tag)
            gx, gy = g(V.nodes[bd, 0], V.nodes[bd, 1])
            dofs += [bd, N + bd]
            vals += [
                np.asarray(gx, float) * np.ones(bd.size),
                np.asarray(gy, float) * np.ones(bd.size),
            ]
        if pin_pressure is None:
            pin_pressure = set(dirichlet) >= set(V.mesh.tag_names)
        self.pinned = bool(pin_pressure)
        if self.pinned:
            dofs.append(np.array([2 * N]))
            vals.append(np.zeros(1))
        d = np.concatenate(dofs)
        v = np.concatenate(vals)
        n = 2 * N + nq
        self.g = np.zeros(n)
        mask = np.zeros(n, dtype=bool)
        self.g[d] = v
        mask[d] = True
        self.free = np.flatnonzero(~mask)
        self.n = n
        self.Z = sp.csr_matrix((nq, nq))

    def _assemble(self, nu: float, w: np.ndarray | None, newton: bool) -> sp.csr_matrix:
        N = self.N
        A = self.A0 * nu
        if w is None:
            Cb = sp.csr_matrix((2 * N, 2 * N))
        else:
            c = self.conv.convection(w)
            Cb = sp.block_diag([c, c], format="csr")
            if newton:
                Cb = Cb + self.conv.newton(w)
        Auu = sp.block_diag([A, A], format="csr") + Cb
        return sp.bmat([[Auu, self.Bt], [self.B, None]], format="csr")

    def residual(self, nu: float, x: np.ndarray, f: np.ndarray | None = None) -> np.ndarray:
        N = self.N
        u, p = x[: 2 * N], x[2 * N :]
        c = self.conv.convection(u)
        ux, uy = u[:N], u[N:]
        r = np.empty(self.n)
        r[:N] = nu * (self.A0 @ ux) + c @ ux
        r[N : 2 * N] = nu * (self.A0 @ uy) + c @ uy
        r[: 2 * N] += self.Bt @ p
        r[2 * N :] = self.B @ u
        if f is not None:
            r[: 2 * N] -= f
        return r

    def _solve(self, K: sp.csr_matrix, r: np.ndarray) -> np.ndarray:
        Kf = K[self.free][:, self.free].tocsc()
        d = np.zeros(self.n)
        d[self.free] = spla.splu(Kf).solve(-r[self.free])
        return d

    def stokes(self, nu: float, f: np.ndarray | None = None) -> np.ndarray:
        x0 = self.g.copy()
        r = self.residual_stokes(nu, x0, f)
        return x0 + self._solve(self._assemble(nu, None, False), r)

    def residual_stokes(self, nu: float, x: np.ndarray, f: np.ndarray | None) -> np.ndarray:
        N = self.N
        u, p = x[: 2 * N], x[2 * N :]
        r = np.empty(self.n)
        r[:N] = nu * (self.A0 @ u[:N])
        r[N : 2 * N] = nu * (self.A0 @ u[N:])
        r[: 2 * N] += self.Bt @ p
        r[2 * N :] = self.B @ u
        if f is not None:
            r[: 2 * N] -= f
        return r

    def solve(
        self,
        nu: float,
        f: np.ndarray | None = None,
        x0: np.ndarray | None = None,
        tol: float = 1e-10,
        switch_tol: float = 1e-2,
        max_picard: int = 25,
        max_newton: int = 15,
    ) -> tuple[np.ndarray, bool, list[float], list[str], int, int, str]:
        """One solve at viscosity ``nu``: (x, ok, history, kinds, n_picard, n_newton, msg)."""
        x = self.stokes(nu, f) if x0 is None else x0.copy()
        r = self.residual(nu, x, f)
        nr = float(np.linalg.norm(r[self.free]))
        r0 = nr
        hist, kinds = [nr], ["stokes" if x0 is None else "start"]
        n_p = n_n = 0
        use_newton = False
        if not np.isfinite(nr):
            return x, False, hist, kinds, 0, 0, "non-finite initial residual"
        while True:  # exits by return
            if nr <= tol * max(r0, 1e-300) or nr < 1e-14:
                return x, True, hist, kinds, n_p, n_n, "converged"
            if not use_newton and nr <= switch_tol * r0:
                use_newton = True
            if not use_newton and n_p >= max_picard:
                use_newton = True  # last resort: try Newton from the current iterate
            if use_newton and n_n >= max_newton:
                return x, False, hist, kinds, n_p, n_n, "max Newton iterations"
            try:
                d = self._solve(self._assemble(nu, x[: 2 * self.N], use_newton), r)
            except RuntimeError:
                return x, False, hist, kinds, n_p, n_n, "singular linear system"
            alpha = 1.0
            for _ in range(8):
                xn = x + alpha * d
                rn = self.residual(nu, xn, f)
                nn = float(np.linalg.norm(rn[self.free]))
                if np.isfinite(nn) and (not use_newton or nn < nr or alpha < 0.01):
                    break
                alpha *= 0.5
            if not np.isfinite(nn):
                return x, False, hist, kinds, n_p, n_n, "non-finite residual"
            x, r, nr = xn, rn, nn
            hist.append(nr)
            if use_newton:
                n_n += 1
                kinds.append("newton")
            else:
                n_p += 1
                kinds.append("picard")
            if nr > 1e8 * r0:
                return x, False, hist, kinds, n_p, n_n, "diverged"


def solve_steady_ns(
    V: P2Space,
    Q: P1Space,
    nu: float,
    dirichlet: Mapping[str, VectorFn],
    f: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
    continuation: Sequence[float] = (),
    tol: float = 1e-10,
    switch_tol: float = 1e-2,
    max_picard: int = 25,
    max_newton: int = 15,
    pressure_mean: float = 0.0,
    problem: SteadyNS | None = None,
    degree: int = 6,
) -> SteadyResult:
    """Steady NS solve. ``dirichlet[tag](x, y) -> (ux, uy)``; ``f(x, y) -> (fx, fy)`` optional.

    ``continuation``: viscosities larger than ``nu`` solved first (e.g. ``(4e-3, 2e-3)``), each
    warm-starting the next. ``pressure_mean`` is the target mean of p when the pressure is pinned
    (all boundaries Dirichlet). ``problem`` reuses precomputed constant operators.
    """
    pb = problem if problem is not None else SteadyNS(V, Q, dirichlet, degree)
    N = pb.N
    fv = None
    if f is not None:
        fv = np.concatenate(
            [
                assembly.load(V, lambda x, y: f(x, y)[0], 8),
                assembly.load(V, lambda x, y: f(x, y)[1], 8),
            ]
        )
    x = None
    hist: list[float] = []
    kinds: list[str] = []
    n_p = n_n = 0
    ok, msg = False, ""
    for nu_k in [*continuation, nu]:
        x, ok, h, k, a, b, msg = pb.solve(nu_k, fv, x, tol, switch_tol, max_picard, max_newton)
        hist += h
        kinds += k
        n_p += a
        n_n += b
        if not ok:
            break
    assert x is not None
    u, p = x[: 2 * N].copy(), x[2 * N :].copy()
    if pb.pinned:
        one = np.ones(Q.ndofs)
        area = norms.integrate(Q, one)
        p = p - norms.integrate(Q, p) / area + pressure_mean
    ok = ok and bool(np.all(np.isfinite(u)) and np.all(np.isfinite(p)))
    return SteadyResult(u, p, ok, n_p + n_n, n_p, n_n, hist, kinds, msg)
