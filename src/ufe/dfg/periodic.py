"""Cycle detection and statistics for periodic vortex shedding (C_L(t) of the DFG 2D-2 case).

Peaks of C_L are located on the time grid and refined by a parabola through three samples
(error O(dt^3) in the peak value). The periodic state is declared when, over the last ``n_cyc``
periods, successive period lengths and peak values change by less than ``tol_T`` / ``tol_A``
(relative). Statistics are then taken over a window of whole periods (Schaefer & Turek 1996 define
C_D,max, C_L,max, St = D f / U_mean and Delta p half a period after the C_L maximum).
"""

from __future__ import annotations

import numpy as np


def parabolic_peak(t: np.ndarray, y: np.ndarray, i: int) -> tuple[float, float]:
    """Vertex of the parabola through samples ``i-1, i, i+1`` of a uniform grid."""
    y0, y1, y2 = y[i - 1], y[i], y[i + 1]
    den = y0 - 2.0 * y1 + y2
    if den == 0.0:
        return float(t[i]), float(y1)
    d = 0.5 * (y0 - y2) / den  # offset in units of dt, in (-1, 1) at a discrete maximum
    d = max(-1.0, min(1.0, d))
    dt = t[i + 1] - t[i]
    return float(t[i] + d * dt), float(y1 - 0.25 * (y0 - y2) * d)


def interp_cubic(t: np.ndarray, y: np.ndarray, tq: float) -> float:
    """Cubic Lagrange interpolation on the 4 samples nearest to ``tq`` (uniform grid ``t``)."""
    dt = t[1] - t[0]
    i = int(np.floor((tq - t[0]) / dt)) - 1
    i = max(0, min(i, t.size - 4))
    ts, ys = t[i : i + 4], y[i : i + 4]
    w = np.ones(4)
    for k in range(4):
        for j in range(4):
            if j != k:
                w[k] *= (tq - ts[j]) / (ts[k] - ts[j])
    return float(w @ ys)


def periodic_state(
    t_pk: np.ndarray, y_pk: np.ndarray, n_cyc: int, tol_T: float, tol_A: float
) -> tuple[bool, float]:
    """(is_periodic, mean period) from the peak lists (uses the last ``n_cyc`` periods)."""
    if t_pk.size < n_cyc + 1:
        return False, float("nan")
    tp, yp = t_pk[-(n_cyc + 1) :], y_pk[-(n_cyc + 1) :]
    T = np.diff(tp)
    dT = np.abs(np.diff(T)) / T[1:]
    dA = np.abs(np.diff(yp)) / np.abs(yp[1:])
    ok = bool(np.all(dT < tol_T) and np.all(dA < tol_A))
    return ok, float(T.mean())


def is_steady(cl: np.ndarray, cd: np.ndarray, n: int, eps: float) -> bool:
    """True if C_L and C_D varied by less than ``eps`` over the last ``n`` samples, and no more
    than over the preceding ``n`` samples (i.e. a decaying, not a growing, perturbation)."""
    if cl.size < 2 * n:
        return False
    out = True
    for y in (cl, cd):
        last, prev = np.ptp(y[-n:]), np.ptp(y[-2 * n : -n])
        out &= bool(last < eps * max(1.0, float(np.abs(y[-n:]).max())) and last <= prev)
    return out


def window_statistics(
    t: np.ndarray, cd: np.ndarray, cl: np.ndarray, dp: np.ndarray, i0: int, n_m: int
) -> dict[str, float]:
    """Scalars over the samples ``i0 .. i0+n_m-1`` (a whole number of periods).

    ``t, cd, cl, dp`` are the full histories (the C_L peak just before the window, and the
    interpolation of Delta p at ``t_peak + T/2``, use neighbouring samples).
    """
    sl = slice(i0, i0 + n_m)
    lo = max(i0 - 3, 1)
    hi = min(i0 + n_m - 1, t.size - 1)
    pk_t, pk_y = [], []
    for i in range(lo, hi):
        if cl[i] > cl[i - 1] and cl[i] >= cl[i + 1]:
            a, b = parabolic_peak(t, cl, i)
            pk_t.append(a)
            pk_y.append(b)
    pk_t, pk_y = np.array(pk_t), np.array(pk_y)
    if pk_t.size < 2:
        raise ValueError("fewer than two C_L peaks in the measurement window")
    T = float((pk_t[-1] - pk_t[0]) / (pk_t.size - 1))
    out: dict[str, float] = {"period": T}

    def ext(y: np.ndarray, sign: float) -> float:
        i = i0 + int(np.argmax(sign * y[sl]))
        if 0 < i < t.size - 1:
            return sign * parabolic_peak(t, sign * y, i)[1]
        return float(y[i])

    for name, y in (("C_D", cd), ("C_L", cl)):
        mx, mn = ext(y, 1.0), ext(y, -1.0)
        out[f"{name}_max"] = mx
        out[f"{name}_amp"] = 0.5 * (mx - mn)
    out["C_D_mean"] = float(cd[sl].mean())
    out["C_L_rms"] = float(np.sqrt(np.mean(cl[sl] ** 2)))
    out["St"] = float(1.0 / T)  # multiplied by D / U_mean by the caller
    halves = [interp_cubic(t, dp, tp + 0.5 * T) for tp in pk_t if tp + 0.5 * T <= t[-1]]
    out["dp_half"] = float(np.mean(halves)) if halves else float("nan")
    out["dp_mean"] = float(dp[sl].mean())
    return out
