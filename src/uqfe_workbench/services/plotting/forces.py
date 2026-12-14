"""Force-history plots for unsteady runs (matplotlib ``Figure`` only; Agg-safe)."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure


def plot_histories(
    fig: Figure,
    t: np.ndarray,
    C_D: np.ndarray,
    C_L: np.ndarray,
    dp: np.ndarray | None = None,
    window: tuple[float, float] | None = None,
) -> Figure:
    """C_D(t), C_L(t) and (optionally) dp(t) as stacked panels; ``window`` = measured interval."""
    fig.clear()
    series = [("C_D", C_D, "C0"), ("C_L", C_L, "C1")]
    if dp is not None and len(dp):
        series.append(("dp", dp, "C2"))
    axes = fig.subplots(len(series), 1, sharex=True)
    axes = np.atleast_1d(axes)
    for ax, (name, y, col) in zip(axes, series, strict=True):
        ax.plot(t, y, color=col, lw=0.9)
        ax.set_ylabel(name)
        ax.grid(alpha=0.3)
        if window is not None:
            ax.axvspan(window[0], window[1], color="0.5", alpha=0.18, label="measured window")
    if window is not None:
        axes[0].legend(loc="upper right", fontsize=7)
    axes[-1].set_xlabel("t")
    return fig


def dominant_frequency(t: np.ndarray, C_L: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """(frequencies, amplitude spectrum, peak frequency) of C_L on a uniform grid (Hann window,
    mean removed, second half of the record to skip the transient). Peak 0.0 if too short."""
    t = np.asarray(t, float)
    y = np.asarray(C_L, float)
    n0 = len(t) // 2 if len(t) >= 64 else 0
    t, y = t[n0:], y[n0:]
    if len(t) < 8:
        return np.zeros(1), np.zeros(1), 0.0
    dt = float(np.median(np.diff(t)))
    w = np.hanning(len(y))
    amp = 2.0 * np.abs(np.fft.rfft((y - y.mean()) * w)) / w.sum()
    f = np.fft.rfftfreq(len(y), dt)
    peak = float(f[1 + int(np.argmax(amp[1:]))]) if len(f) > 2 else 0.0
    return f, amp, peak


def plot_spectrum(
    fig: Figure, t: np.ndarray, C_L: np.ndarray, st_scale: float | None = None
) -> Figure:
    """Amplitude spectrum of C_L with the dominant peak marked. ``st_scale`` = D / U_mean turns the
    peak frequency into a Strouhal number in the annotation."""
    fig.clear()
    ax = fig.add_subplot(111)
    f, amp, peak = dominant_frequency(t, C_L)
    ax.plot(f, amp, color="C1")
    if peak > 0:
        txt = f"f = {peak:.3f}" + (f", St = {peak * st_scale:.3f}" if st_scale else "")
        ax.axvline(peak, color="C3", ls="--", lw=0.8)
        ax.annotate(txt, (peak, 0.95), xycoords=("data", "axes fraction"), ha="left", va="top",
                    fontsize=8, color="C3")  # fmt: skip
        ax.set_xlim(0, max(4 * peak, 1e-9))
    ax.set_xlabel("frequency")
    ax.set_ylabel("|C_L| amplitude")
    ax.grid(alpha=0.3)
    return fig
