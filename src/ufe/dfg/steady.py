"""Driver for the steady DFG benchmark: ``run_steady(config) -> RunResult``.

Mesh from ``make_dfg_mesh(level, geometry)``; Picard/Newton solve (``ufe.ns.steady``); forces by the
volume formulation (``ufe.dfg.qoi``). Coefficients use ``U_mean = 2 U_max / 3`` and the reference
diameter D = 0.1. Solver options may be given in ``config.extra`` (``tol``, ``max_picard``,
``max_newton``, ``switch_tol``, ``continuation`` list of viscosities). Constant operators are cached
per (level, geometry) within the process; the nonlinear solve restarts from Stokes every call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ufe.dfg import qoi
from ufe.dfg.case import DFGConfig, RunResult, RunStatus
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.dfg import MeshInvalidError, make_dfg_mesh
from ufe.ns.bc import dfg_dirichlet
from ufe.ns.steady import SteadyNS, solve_steady_ns


@dataclass
class _Setup:
    mesh: object
    V: P2Space
    Q: P1Space
    problem: SteadyNS


_CACHE: dict[tuple, _Setup] = {}
_CACHE_MAX = 8


def _setup(config: DFGConfig) -> _Setup:
    # The cached SteadyNS holds the Dirichlet data, so every quantity entering it (geometry,
    # U_max, inflow_asym) must be in the key (bug found by T09: U_max was missing).
    key = (
        config.level,
        config.xc,
        config.yc,
        config.a,
        config.b,
        config.angle,
        config.inflow_asym,
        config.U_max,
    )
    hit = _CACHE.get(key)
    if hit is None:
        mesh = make_dfg_mesh(config.level, config.geometry())
        V = P2Space(mesh)
        Q = P1Space(V)
        hit = _Setup(mesh, V, Q, SteadyNS(V, Q, dfg_dirichlet(config)))
        if len(_CACHE) >= _CACHE_MAX:
            _CACHE.pop(next(iter(_CACHE)))
        _CACHE[key] = hit
    return hit


def clear_cache() -> None:
    _CACHE.clear()


def run_steady(config: DFGConfig) -> RunResult:
    """Solve the steady DFG problem for ``config`` and extract C_D, C_L, dp, L_a, Re."""
    t0 = time.perf_counter()
    try:
        st = _setup(config)
    except MeshInvalidError as exc:
        return RunResult(RunStatus.INVALID_INPUT, config, info={"message": str(exc)})
    ex = config.extra
    try:
        res = solve_steady_ns(
            st.V,
            st.Q,
            config.nu,
            dfg_dirichlet(config),
            continuation=tuple(ex.get("continuation", ())),
            tol=float(ex.get("tol", 1e-10)),
            switch_tol=float(ex.get("switch_tol", 1e-2)),
            max_picard=int(ex.get("max_picard", 25)),
            max_newton=int(ex.get("max_newton", 15)),
            problem=st.problem,
        )
    except (RuntimeError, ValueError, FloatingPointError) as exc:
        return RunResult(RunStatus.ERROR, config, info={"message": repr(exc)})
    info = {
        "wall_time": time.perf_counter() - t0,
        "iterations": res.iterations,
        "n_picard": res.n_picard,
        "n_newton": res.n_newton,
        "n_dofs": int(2 * st.V.ndofs + st.Q.ndofs),
        "residual": res.residuals[-1] if res.residuals else float("nan"),
        "residual_history": list(res.residuals),
        "message": res.message,
    }
    if not res.converged:
        finite = np.all(np.isfinite(res.u)) and np.all(np.isfinite(res.p))
        status = RunStatus.NOT_CONVERGED if finite else RunStatus.DIVERGED
        return RunResult(status, config, info=info)
    geom = config.geometry()
    fd, fl = qoi.ForceEvaluator(st.V, st.Q, config.nu).forces(res.u, res.p)
    cd, cl = qoi.coefficients(fd, fl, config.U_mean, config.D)
    scalars = {
        "C_D": cd,
        "C_L": cl,
        "dp": qoi.pressure_difference(st.mesh, geom, res.p),
        "L_a": qoi.recirculation_length(st.V, res.u, geom),
        "Re": config.Re,
    }
    n = st.V.ndofs
    fields = {"u_x": res.u[:n].copy(), "u_y": res.u[n:].copy(), "p": res.p.copy()}
    info["wall_time"] = time.perf_counter() - t0
    return RunResult(RunStatus.OK, config, scalars, fields, info)
