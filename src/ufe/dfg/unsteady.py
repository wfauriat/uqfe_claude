"""Driver for the unsteady DFG benchmark (2D-2 periodic shedding): ``run_unsteady(config)``.

Pipeline: mesh -> Stokes initial state -> BDF2 semi-implicit steps (``ufe.ns.unsteady``) with
C_D, C_L (volume-form forces including the inertia term, ``ufe.dfg.qoi``) and the pressure
difference recorded every step -> cycle detection on C_L (``ufe.dfg.periodic``) -> statistics and
phase-independent fields accumulated on the fly over ``K`` whole periods.

Solver options in ``config.extra`` (defaults in brackets): ``K`` (4) measured periods,
``n_cyc`` (4), ``tol_T`` / ``tol_A`` (1e-3) periodicity tolerances, ``amp_min`` (0.05) smallest
C_L peak that counts as shedding, ``t_max`` (200) time cap if ``t_end`` = 0, ``solver``
("gmres" | "lu"), ``refactor_every`` (20), ``checkpoint_every`` (500 steps, rounded to a multiple of
``refactor_every``), ``perturb`` (0.0; amplitude of an initial v-bump to trigger shedding on
symmetric set-ups), ``steady_window`` (10 time units),
``steady_eps`` (1e-5). ``t_end`` > 0 is a hard cap on the simulated time: the run stops there with
NOT_CONVERGED if the measurement window is not complete.

Time-mean fields ``u_x_mean, u_y_mean`` (P2 nodes), ``p_mean`` (P1), RMS fluctuations ``u_rms``
(sqrt of mean |u - mean|^2) and ``p_rms``, and the first-harmonic amplitude of v,
``v_h1_amp = 2 |sum_j v_j exp(-i w t_j)| / n`` over the window (``w = 2 pi K / (n dt)``).

Optional field snapshots (off by default; the run is bit-identical without them):
``extra["snapshots"] = {"mode": "period" | "uniform", "n": int <= 200, "dtype": "float32"}``.
``"period"`` stores ``n`` frames evenly spaced in phase over the LAST measured period (a seamless
loop; ``n`` is capped by the steps per period; only available once the periodic window was found);
``"uniform"`` stores ``n`` frames evenly spaced over the whole run (a stride-doubling buffer keeps
the memory at most ``2 n`` frames). Frames (``u`` both components, ``p``) are float32, part of the
checkpoints, and returned as ``RunResult.info["snapshots"] = {"t", "u", "p", "mode"}``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ufe.dfg import periodic, qoi
from ufe.dfg.case import DFGConfig, RunResult, RunStatus
from ufe.dfg.checkpoint import load_checkpoint, remove_checkpoint, save_checkpoint
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.dfg import MeshInvalidError, make_dfg_mesh
from ufe.ns.bc import dfg_dirichlet
from ufe.ns.stokes import solve_stokes
from ufe.ns.unsteady import DivergedError, State, UnsteadyNS

DEFAULT_DT = {0: 1.0 / 200.0, 1: 1.0 / 200.0, 2: 1.0 / 200.0}


class RunInterrupted(RuntimeError):
    """Raised by the test hook ``_interrupt_at`` to emulate a crash after a checkpoint."""


def default_dt(config: DFGConfig) -> float:
    """CFL-type rule: level default scaled by the maximal inflow speed relative to 1.5."""
    return DEFAULT_DT[config.level] * min(1.0, 1.5 / max(config.U_max, 1e-12))


_ARR = (
    "u", "uprev", "p", "t_hist", "cd_hist", "cl_hist", "dp_hist", "pk_t", "pk_y",
    "s1u", "s2u", "s1p", "s2p", "hre", "him",
)  # fmt: skip


class _Snap:
    """Snapshot buffer (see module docstring); ``observe`` is called after every step."""

    def __init__(self, mode: str, n: int, dtype: str = "float32"):
        if mode not in ("period", "uniform"):
            raise ValueError("snapshots mode must be 'period' or 'uniform'")
        self.mode, self.n, self.dtype = mode, max(1, min(int(n), 200)), np.dtype(dtype)
        self.t: list[float] = []
        self.u: list[np.ndarray] = []
        self.p: list[np.ndarray] = []
        self.stride = 1
        self.targets: set[int] | None = None

    def _add(self, s: State) -> None:
        self.t.append(float(s.t))
        self.u.append(s.u.astype(self.dtype))
        self.p.append(s.p.astype(self.dtype))

    def observe(self, s: State, acc: _Acc, k: int, K: int) -> None:
        if self.mode == "uniform":
            if s.step % self.stride == 0:
                self._add(s)
                if len(self.t) >= 2 * self.n:  # thin out: keep the frames at multiples of 2 stride
                    for lst in (self.t, self.u, self.p):
                        del lst[0::2]
                    self.stride *= 2
            return
        if self.targets is None and acc.win_start >= 0:
            tp = max(1, int(round(acc.n_m / K)))  # steps in the last measured period
            ne = min(self.n, tp)
            j = acc.n_m - tp + (np.arange(ne) * tp) // ne
            self.targets = {int(acc.win_start + x) for x in j}
        if self.targets is not None and k in self.targets:
            self._add(s)

    def result(self, s: State, acc: _Acc) -> dict | None:
        t, u, p = self.t, self.u, self.p
        if self.mode == "uniform" and len(t) > self.n:
            idx = np.unique(np.round(np.linspace(0, len(t) - 1, self.n)).astype(int))
            t, u, p = [t[i] for i in idx], [u[i] for i in idx], [p[i] for i in idx]
        if not t and acc.steady:  # steady flow: the one frame is the final state
            self._add(s)
            t, u, p = self.t, self.u, self.p
        if not t:
            return None
        return {"t": np.asarray(t), "u": np.stack(u), "p": np.stack(p), "mode": self.mode}

    def pack(self) -> dict:
        d = self.dtype
        return {
            "snap_t": np.array(self.t), "snap_stride": np.int64(self.stride),
            "snap_u": np.stack(self.u) if self.u else np.zeros((0, 0), d),
            "snap_p": np.stack(self.p) if self.p else np.zeros((0, 0), d),
        }  # fmt: skip

    def unpack(self, d: dict) -> None:
        if "snap_t" not in d:
            return
        self.t = d["snap_t"].tolist()
        self.u, self.p = list(d["snap_u"]), list(d["snap_p"])
        self.stride = int(d["snap_stride"])


class _Acc:
    """Mutable run state beyond the flow fields: histories, peaks, window accumulators."""

    def __init__(self, N: int, nq: int):
        self.t_hist: list[float] = []
        self.cd_hist: list[float] = []
        self.cl_hist: list[float] = []
        self.dp_hist: list[float] = []
        self.pk_t: list[float] = []
        self.pk_y: list[float] = []
        self.win_start = -1  # sample index where the measurement window begins (-1: not yet)
        self.n_m = 0
        self.t_periodic = float("nan")
        self.steady = False
        self.s1u = np.zeros(2 * N)
        self.s2u = np.zeros(N)
        self.s1p = np.zeros(nq)
        self.s2p = np.zeros(nq)
        self.hre = np.zeros(N)
        self.him = np.zeros(N)
        self.n_acc = 0


def _pack(s: State, a: _Acc, snap: _Snap | None = None) -> dict:
    d = {
        "u": s.u, "uprev": s.uprev, "p": s.p, "t": np.float64(s.t), "step": np.int64(s.step),
        "t_hist": np.array(a.t_hist), "cd_hist": np.array(a.cd_hist),
        "cl_hist": np.array(a.cl_hist), "dp_hist": np.array(a.dp_hist),
        "pk_t": np.array(a.pk_t), "pk_y": np.array(a.pk_y),
        "win_start": np.int64(a.win_start), "n_m": np.int64(a.n_m),
        "t_periodic": np.float64(a.t_periodic), "steady": np.bool_(a.steady),
        "s1u": a.s1u, "s2u": a.s2u, "s1p": a.s1p, "s2p": a.s2p, "hre": a.hre, "him": a.him,
        "n_acc": np.int64(a.n_acc),
    }  # fmt: skip
    if snap is not None:
        d.update(snap.pack())
    return d


def _unpack(d: dict, N: int, nq: int) -> tuple[State, _Acc]:
    a = _Acc(N, nq)
    for k in ("t_hist", "cd_hist", "cl_hist", "dp_hist", "pk_t", "pk_y"):
        setattr(a, k, d[k].tolist())
    for k in ("s1u", "s2u", "s1p", "s2p", "hre", "him"):
        setattr(a, k, d[k].copy())
    a.win_start, a.n_m = int(d["win_start"]), int(d["n_m"])
    a.t_periodic, a.steady, a.n_acc = float(d["t_periodic"]), bool(d["steady"]), int(d["n_acc"])
    return State(d["u"].copy(), d["uprev"].copy(), d["p"].copy(), float(d["t"]), int(d["step"])), a


def run_unsteady(
    config: DFGConfig,
    checkpoint_dir: str | Path | None = None,
    *,
    progress: Callable[[dict], None] | None = None,
    progress_every: int = 20,
    _interrupt_at: int | None = None,
    _keep_state: bool = False,
) -> RunResult:
    """Integrate the DFG problem to the periodic state and measure; see module docstring.

    ``progress`` (optional, plain Python) is called every ``progress_every`` steps (overridable by
    ``config.extra["progress_every"]``) with ``{"t", "step", "C_D", "C_L"}`` (latest values);
    exceptions it raises propagate.
    """
    t_wall0 = time.perf_counter()
    ex = config.extra
    K = int(ex.get("K", 4))
    n_cyc = int(ex.get("n_cyc", 4))
    tol_T, tol_A = float(ex.get("tol_T", 1e-3)), float(ex.get("tol_A", 1e-3))
    amp_min = float(ex.get("amp_min", 0.05))
    R = int(ex.get("refactor_every", 20))
    p_every = max(1, int(ex.get("progress_every", progress_every)))
    sn = ex.get("snapshots")
    snap = None
    if sn:
        snap = _Snap(sn.get("mode", "period"), sn.get("n", 48), sn.get("dtype", "float32"))
    ck_every = max(R, (int(ex.get("checkpoint_every", 500)) // R) * R)
    dt = config.dt if config.dt > 0 else default_dt(config)
    t_cap = config.t_end if config.t_end > 0 else float(ex.get("t_max", 200.0))
    n_cap = int(round(t_cap / dt))
    try:
        mesh = make_dfg_mesh(config.level, config.geometry())
    except MeshInvalidError as exc:
        return RunResult(RunStatus.INVALID_INPUT, config, info={"message": str(exc)})
    V = P2Space(mesh)
    Q = P1Space(V)
    N, nq = V.ndofs, Q.ndofs
    bc0 = dfg_dirichlet(config)
    bc = {tag: (lambda x, y, t, f=f: f(x, y)) for tag, f in bc0.items()}
    ns = UnsteadyNS(
        V, Q, config.nu, dt, bc, solver=str(ex.get("solver", "gmres")), refactor_every=R,
        refresh_iters=int(ex.get("refresh_iters", 6)), gmres_rtol=float(ex.get("gmres_rtol", 1e-8)),
        u_bound=10.0 * config.U_max,
    )  # fmt: skip
    force = qoi.ForceEvaluator(V, Q, config.nu)
    pf, pr = qoi.probe_vertices(mesh, config.geometry())
    chash = config.hash()
    ck = load_checkpoint(checkpoint_dir, chash) if checkpoint_dir is not None else None
    resumed = ck is not None
    if resumed:
        s, acc = _unpack(ck, N, nq)
        if snap is not None:
            snap.unpack(ck)
    else:
        sol = solve_stokes(
            mesh, config.nu, {k: (lambda x, y, f=f: f(x, y)) for k, f in bc0.items()}
        )
        u0 = sol.u.copy()
        pert = float(ex.get("perturb", 0.0))
        if pert:
            x, y = V.nodes[:, 0], V.nodes[:, 1]
            u0[N:] += pert * np.exp(-(((x - 0.5) / 0.1) ** 2 + ((y - 0.2) / 0.1) ** 2))
        s = ns.initial_state(u0, sol.p)
        acc = _Acc(N, nq)
    scale = 2.0 / (config.U_mean**2 * config.D)
    steady_n = int(round(float(ex.get("steady_window", 10.0)) / dt))
    steady_eps = float(ex.get("steady_eps", 1e-5))
    status: RunStatus | None = None
    message = ""
    try:
        while status is None:
            if s.step >= n_cap:
                status, message = RunStatus.NOT_CONVERGED, "time cap reached before periodic state"
                break
            if _interrupt_at is not None and s.step >= _interrupt_at:
                raise RunInterrupted(f"interrupted at step {s.step}")
            old = s
            s = ns.step(old)
            if old.step == 0:  # inertia term: BDF time derivative at the new level
                dudt = (s.u - old.u) / dt
            else:
                dudt = (1.5 * s.u - 2.0 * old.u + 0.5 * old.uprev) / dt
            fd, fl = force.forces(s.u, s.p, dudt)
            acc.t_hist.append(s.t)
            acc.cd_hist.append(scale * fd)
            acc.cl_hist.append(scale * fl)
            acc.dp_hist.append(float(s.p[pf] - s.p[pr]))
            if progress is not None and s.step % p_every == 0:
                progress(
                    {"t": float(s.t), "step": int(s.step), "C_D": acc.cd_hist[-1],
                     "C_L": acc.cl_hist[-1]}
                )  # fmt: skip
            k = len(acc.t_hist) - 1
            if acc.win_start < 0:
                _detect(acc, k, dt, K, n_cyc, tol_T, tol_A, amp_min, steady_n, steady_eps)
            if 0 <= acc.win_start <= k < acc.win_start + acc.n_m:
                _accumulate(acc, s, N, K, k - acc.win_start)
            if snap is not None:
                snap.observe(s, acc, k, K)
            if acc.steady or (acc.win_start >= 0 and k + 1 >= acc.win_start + acc.n_m):
                status = RunStatus.OK
            elif checkpoint_dir is not None and s.step % ck_every == 0:
                save_checkpoint(checkpoint_dir, chash, _pack(s, acc, snap))
    except DivergedError as exc:
        info = _info(ns, s, acc, dt, t_wall0, resumed, N, nq)
        info.update(t_fail=exc.t, step_fail=exc.step, reason=exc.reason, message=str(exc))
        return RunResult(RunStatus.DIVERGED, config, info=info)
    info = _info(ns, s, acc, dt, t_wall0, resumed, N, nq)
    info["message"] = message
    if snap is not None and (frames := snap.result(s, acc)) is not None:
        info["snapshots"] = frames
    if _keep_state:
        info["_state"] = _pack(s, acc, snap)
    if status != RunStatus.OK:
        return RunResult(status, config, info=info)
    scalars, fields = _finalise(acc, config, N, s)
    info["period"] = scalars.pop("period", 0.0)
    if acc.steady:
        info["note"] = "flow stayed steady (sub-critical): shedding = 0"
    if checkpoint_dir is not None:
        remove_checkpoint(checkpoint_dir, chash)
    return RunResult(RunStatus.OK, config, scalars, fields, info)


def _detect(acc, k, dt, K, n_cyc, tol_T, tol_A, amp_min, steady_n, steady_eps) -> None:
    """Update C_L peaks with sample k-1 and test for a periodic (or steady) state."""
    cl = acc.cl_hist
    if k >= 2 and cl[k - 1] > cl[k - 2] and cl[k - 1] >= cl[k] and cl[k - 1] > amp_min:
        t_h, c_h = np.asarray(acc.t_hist[k - 2 : k + 1]), np.asarray(cl[k - 2 : k + 1])
        tp, yp = periodic.parabolic_peak(t_h, c_h, 1)
        acc.pk_t.append(tp)
        acc.pk_y.append(yp)
        ok, T = periodic.periodic_state(
            np.asarray(acc.pk_t), np.asarray(acc.pk_y), n_cyc, tol_T, tol_A
        )
        if ok:
            acc.win_start = k
            acc.n_m = int(round(K * T / dt))
            acc.t_periodic = acc.pk_t[-(n_cyc + 1)]
            return
    if k % 100 == 0 and k >= 2 * steady_n > 0:
        a = np.asarray(acc.cl_hist[-2 * steady_n :])
        b = np.asarray(acc.cd_hist[-2 * steady_n :])
        if periodic.is_steady(a, b, steady_n, steady_eps):
            acc.steady = True


def _accumulate(acc: _Acc, s: State, N: int, K: int, j: int) -> None:
    u = s.u
    acc.s1u += u
    acc.s2u += u[:N] ** 2 + u[N:] ** 2
    acc.s1p += s.p
    acc.s2p += s.p**2
    ph = 2.0 * np.pi * K * j / acc.n_m
    acc.hre += u[N:] * np.cos(ph)
    acc.him -= u[N:] * np.sin(ph)
    acc.n_acc += 1


def _info(ns, s: State, acc: _Acc, dt, t_wall0, resumed, N, nq) -> dict:
    st = ns.stats
    n = max(st.n_steps, 1)
    return {
        "wall_time": time.perf_counter() - t_wall0,
        "dt": dt,
        "n_steps": s.step,
        "t_final": s.t,
        "resumed": resumed,
        "n_dofs": int(2 * N + nq),
        "t_periodic": acc.t_periodic,
        "time_per_step": (st.t_assemble + st.t_solve) / n,
        "n_factor": st.n_factor,
        "n_gmres_iter": st.n_gmres_iter,
        "n_fallback": st.n_fallback,
        "history": {
            "t": np.asarray(acc.t_hist),
            "C_D": np.asarray(acc.cd_hist),
            "C_L": np.asarray(acc.cl_hist),
            "dp": np.asarray(acc.dp_hist),
        },
    }


def _finalise(acc: _Acc, config: DFGConfig, N: int, s: State):
    t, cd, cl, dp = (np.asarray(x) for x in (acc.t_hist, acc.cd_hist, acc.cl_hist, acc.dp_hist))
    if acc.steady:
        z = 0.0
        sc = {
            "C_D_max": cd[-1], "C_D_mean": cd[-1], "C_D_amp": z, "C_L_max": cl[-1],
            "C_L_amp": z, "C_L_rms": abs(cl[-1]), "St": z, "dp_half": dp[-1], "dp_mean": dp[-1],
            "t_periodic": float(t[-1]), "shedding": z, "period": z,
        }  # fmt: skip
        sc = {k: float(v) for k, v in sc.items()}
        zeros_u, zeros_p = np.zeros(N), np.zeros_like(s.p)
        fields = {
            "u_x_mean": s.u[:N].copy(), "u_y_mean": s.u[N:].copy(), "p_mean": s.p.copy(),
            "u_rms": zeros_u, "p_rms": zeros_p, "v_h1_amp": zeros_u.copy(),
        }  # fmt: skip
        return sc, fields
    w = periodic.window_statistics(t, cd, cl, dp, acc.win_start, acc.n_m)
    n = acc.n_acc
    sc = {
        "C_D_max": w["C_D_max"], "C_D_mean": w["C_D_mean"], "C_D_amp": w["C_D_amp"],
        "C_L_max": w["C_L_max"], "C_L_amp": w["C_L_amp"], "C_L_rms": w["C_L_rms"],
        "St": w["St"] * config.D / config.U_mean, "dp_half": w["dp_half"],
        "dp_mean": w["dp_mean"], "t_periodic": acc.t_periodic, "shedding": 1.0,
        "period": w["period"],
    }  # fmt: skip
    m = acc.s1u / n
    mp = acc.s1p / n
    fields = {
        "u_x_mean": m[:N], "u_y_mean": m[N:], "p_mean": mp,
        "u_rms": np.sqrt(np.maximum(acc.s2u / n - (m[:N] ** 2 + m[N:] ** 2), 0.0)),
        "p_rms": np.sqrt(np.maximum(acc.s2p / n - mp**2, 0.0)),
        "v_h1_amp": 2.0 * np.hypot(acc.hre, acc.him) / n,
    }  # fmt: skip
    return sc, fields
