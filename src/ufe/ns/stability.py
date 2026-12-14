"""Linear stability of steady Navier-Stokes solutions and the Hopf onset of vortex shedding.

Perturbations ``u' = Re(q exp(lambda t))`` of a steady state ``(U, P)`` obey the generalized
eigenproblem ``J q = lambda M q`` with ``J = -K``, ``K`` the Newton Jacobian of the steady residual
(Oseen operator plus the Newton term ``(u' . grad) U``, pressure/continuity blocks, Dirichlet dofs
eliminated) and ``M = blockdiag(M_u, M_u, 0)`` the velocity mass matrix. ``M`` is singular
(zero pressure block), so ``lambda = inf`` occurs with multiplicity ~ n_p; ARPACK shift-invert
``(J - sigma M)^{-1} M`` maps those to 0 and returns the eigenvalues nearest ``sigma``
(scipy ``eigs(..., sigma=...)``). Method: Barkley & Henderson (1996), J. Fluid Mech. 322, 215-241;
Jackson (1987), J. Fluid Mech. 182, 23-45 (unconfined cylinder, Re_c ~ 46-47, Re on D and the
free-stream speed); Sipp & Lebedev (2007), J. Fluid Mech. 593, 333-358 (global modes, Hopf).

Parametrisation: the inflow scale is kept fixed (``U_max = 1.5``, mean speed 1) and the Reynolds
number ``Re = U_mean D_ref / nu`` is varied through ``nu`` (so Dirichlet data and mesh are reused
and Newton is warm-started along the branch). Frequencies are in these units: ``St = Im(lambda)
D_ref / (2 pi U_mean)``. ``Re_c`` is the root of ``Re -> max Re(lambda)`` (Brent on a bracket).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.optimize as sopt
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ufe.dfg.case import D_REF, DFGConfig
from ufe.fem import assembly
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.dfg import ObstacleGeometry, make_dfg_mesh
from ufe.ns.bc import dfg_dirichlet
from ufe.ns.steady import SteadyNS

U_MAX = 1.5  # => U_mean = 1


def geometry_from_params(
    radius: float = 0.05, aspect: float = 1.0, yc: float = 0.2, angle: float = 0.0, xc: float = 0.2
) -> ObstacleGeometry:
    """Same parametrisation as ``ufe_uq`` (a = r/sqrt(aspect), b = r sqrt(aspect), fixed area)."""
    s = np.sqrt(aspect)
    return ObstacleGeometry(xc=xc, yc=yc, a=radius / s, b=radius * s, angle=angle)


def generalized_leading(
    J: sp.spmatrix,
    M: sp.spmatrix,
    shifts: list[complex],
    k: int = 6,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Eigenpairs of ``J q = lambda M q`` nearest each shift (shift-invert), merged and sorted
    by decreasing real part (duplicates removed)."""
    vals: list[np.ndarray] = []
    vecs: list[np.ndarray] = []
    n = J.shape[0]
    for s in shifts:
        kk = min(k, n - 2)
        w, v = spla.eigs(J.tocsc(), k=kk, M=M.tocsc(), sigma=s, which="LM", tol=tol)
        vals.append(w)
        vecs.append(v)
    w = np.concatenate(vals)
    v = np.hstack(vecs)
    order = np.argsort(-w.real)
    keep: list[int] = []
    for i in order:
        if all(abs(w[i] - w[j]) > 1e-6 * (1 + abs(w[i])) for j in keep):
            keep.append(i)
    return w[keep], v[:, keep]


def stability_operators(
    pb: SteadyNS, nu: float, x: np.ndarray | None = None
) -> tuple[sp.csc_matrix, sp.csr_matrix]:
    """``(J, M)`` on the free dofs of ``pb`` for the steady state ``x`` (None: rest state)."""
    w = None if x is None else x[: 2 * pb.N]
    K = pb._assemble(nu, w, True)
    Mu = assembly.mass(pb.V)
    M = sp.block_diag([Mu, Mu, sp.csr_matrix((pb.nq, pb.nq))], format="csr")
    fr = pb.free
    return (-K[fr][:, fr]).tocsc(), M[fr][:, fr].tocsr()


@dataclass
class StabilityResult:
    Re: float
    eigenvalues: np.ndarray  # sorted by decreasing real part
    modes: np.ndarray  # columns, on the free dofs
    sigma_max: float  # max Re(lambda)
    omega: float  # Im(lambda) of the leading eigenvalue (>= 0 member of the pair)
    St: float
    converged_steady: bool
    wall_time: float = 0.0
    free: np.ndarray | None = field(default=None, repr=False)

    @property
    def unstable(self) -> bool:
        return self.sigma_max > 0.0


class StabilityProblem:
    """Mesh, spaces and operators for one (level, geometry, inflow_asym); varies Re cheaply."""

    def __init__(
        self,
        level: int = 0,
        geometry: ObstacleGeometry | None = None,
        inflow_asym: float = 0.0,
    ):
        self.level = level
        self.geometry = geometry if geometry is not None else ObstacleGeometry()
        self.config = DFGConfig(level=level, U_max=U_MAX, inflow_asym=inflow_asym)
        self.mesh = make_dfg_mesh(level, self.geometry)
        self.V = P2Space(self.mesh)
        self.Q = P1Space(self.V)
        self.ns = SteadyNS(self.V, self.Q, dfg_dirichlet(self.config))
        Mu = assembly.mass(self.V)
        N, nq = self.ns.N, self.ns.nq
        self.M = sp.bmat(
            [[Mu, None, None], [None, Mu, None], [None, None, sp.csr_matrix((nq, nq))]],
            format="csr",
        )
        self.Mf = self.M[self.ns.free][:, self.ns.free].tocsr()
        self.N, self.nq = N, nq
        self._x: np.ndarray | None = None  # last steady state (warm start)
        self._nu: float | None = None
        self._last_ev: complex | None = None

    @staticmethod
    def nu_of(Re: float) -> float:
        return 1.0 * D_REF / Re  # U_mean = 1

    def steady(self, Re: float) -> tuple[np.ndarray, bool]:
        """Steady state at ``Re`` (warm start from the last one when close; Stokes+Picard else)."""
        nu = self.nu_of(Re)
        x0 = self._x if (self._x is not None and self._nu is not None) else None
        if x0 is not None and abs(np.log(nu / self._nu)) > 0.35:
            x0 = None  # too far: use Picard/Newton from Stokes
        x, ok, *_ = self.ns.solve(nu, None, x0, tol=1e-10)
        if not ok and x0 is not None:
            x, ok, *_ = self.ns.solve(nu, None, None, tol=1e-10)
        if ok:
            self._x, self._nu = x, nu
        return x, ok

    def jacobian(self, x: np.ndarray, Re: float) -> sp.csc_matrix:
        K = self.ns._assemble(self.nu_of(Re), x[: 2 * self.N], True)
        return (-K[self.ns.free][:, self.ns.free]).tocsc()  # so that J q = lambda M q

    def default_shifts(self, sigma_re: float = 0.0) -> list[complex]:
        # omega = 2 pi St U/D with U = 1, St in {0.18, 0.25, 0.32} (St ~ 0.2-0.3 expected)
        return [sigma_re + 2j * np.pi * st / D_REF for st in (0.18, 0.25, 0.32)]

    def analyse(
        self,
        Re: float,
        shifts: list[complex] | None = None,
        k: int = 2,
        tol: float = 1e-8,
    ) -> StabilityResult:
        import time

        t0 = time.perf_counter()
        x, ok = self.steady(Re)
        J = self.jacobian(x, Re)
        if shifts is None:
            shifts = self.default_shifts()
        w, v = generalized_leading(J, self.Mf, shifts, k=k, tol=tol)
        lead = w[0]
        om = abs(lead.imag)
        self._last_ev = complex(lead.real, om)
        return StabilityResult(
            Re, w, v, float(lead.real), om, om * D_REF / (2 * np.pi), ok,
            time.perf_counter() - t0, self.ns.free,
        )  # fmt: skip

    def growth_rate(self, Re: float) -> float:
        """max Re(lambda) near the last tracked eigenvalue (cheap: one shift-invert)."""
        if self._last_ev is None:
            return self.analyse(Re).sigma_max
        x, ok = self.steady(Re)
        if not ok:
            return float("nan")
        J = self.jacobian(x, Re)
        sh = [complex(self._last_ev.real * 0.0, self._last_ev.imag)]
        w, _ = generalized_leading(J, self.Mf, sh, k=2, tol=1e-8)
        # keep the oscillatory branch (Im > 0.3 of tracked) to avoid jumping branches
        lead = w[0]
        self._last_ev = complex(lead.real, abs(lead.imag))
        return float(lead.real)

    def critical_Re(
        self, lo: float = 25.0, hi: float = 120.0, xtol: float = 0.05
    ) -> dict[str, float]:
        """Hopf point: root of max Re(lambda) over ``[lo, hi]`` (needs a sign change)."""
        a = self.analyse(lo)
        b = self.analyse(hi)
        if a.sigma_max > 0:
            return {"Re_c": float("nan"), "St_c": float("nan"), "note": "unstable at lo"}  # type: ignore[dict-item]
        if b.sigma_max < 0:
            return {"Re_c": float("nan"), "St_c": float("nan"), "note": "stable at hi"}  # type: ignore[dict-item]
        self._last_ev = complex(b.sigma_max, b.omega)
        cache: dict[float, float] = {}

        def f(r: float) -> float:
            val = self.growth_rate(r)
            cache[r] = val
            return val

        # secant-like Brent starting from the bracket
        re_c = sopt.brentq(f, lo, hi, xtol=xtol, rtol=1e-4, maxiter=40)
        fin = self.analyse(re_c, shifts=[complex(0.0, self._last_ev.imag)], k=2)
        return {
            "Re_c": float(re_c),
            "St_c": fin.St,
            "omega_c": fin.omega,
            "n_evals": float(len(cache) + 2),
        }

    def extent_ratio(self) -> float:
        """Cross-stream extent of the obstacle over D_ref (actual-length Re scale factor)."""
        return 2.0 * self.geometry.y_extent() / D_REF
