"""Campaign plots: design pair plot, status histogram, input-vs-output scatter.

Pure matplotlib ``Figure`` functions (no pyplot state, no Qt): ``fn(fig, ...)`` draws into ``fig``.
"""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

STATUS_COLORS = {
    "OK": "#2a9d8f",
    "DIVERGED": "#e76f51",
    "NOT_CONVERGED": "#f4a261",
    "INVALID_INPUT": "#8d99ae",
    "TIMEOUT": "#e9c46a",
    "ERROR": "#d62828",
}


def plot_pair(fig: Figure, X: np.ndarray, names: list[str], bins: int = 12) -> None:
    """Scatter matrix: histograms on the diagonal, scatter below. Constant columns are skipped."""
    X = np.atleast_2d(np.asarray(X, float))
    keep = [j for j in range(X.shape[1]) if np.ptp(X[:, j]) > 0]
    fig.clear()
    d = len(keep)
    if d == 0:
        fig.add_subplot(111).text(0.5, 0.5, "no varying parameter", ha="center", va="center")
        return
    axs = fig.subplots(d, d, squeeze=False)
    for a, i in enumerate(keep):
        for b, j in enumerate(keep):
            ax = axs[a, b]
            if b > a:
                ax.set_visible(False)
                continue
            if a == b:
                ax.hist(X[:, i], bins=bins, color="#457b9d")
                ax.set_yticks([])
            else:
                ax.scatter(X[:, j], X[:, i], s=8, color="#1d3557", alpha=0.7)
            ax.tick_params(labelsize=7)
            if a == d - 1:
                ax.set_xlabel(names[j], fontsize=8)
            else:
                ax.set_xticklabels([])
            if b == 0 and a > 0:
                ax.set_ylabel(names[i], fontsize=8)
            elif b > 0:
                ax.set_yticklabels([])


def plot_status_hist(fig: Figure, counts: dict[str, int]) -> None:
    fig.clear()
    ax = fig.add_subplot(111)
    names = list(counts)
    ax.bar(names, [counts[k] for k in names], color=[STATUS_COLORS.get(k, "#555") for k in names])
    ax.set_ylabel("runs")
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)


def plot_scatter_xy(
    fig: Figure,
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    status: np.ndarray | None = None,
) -> None:
    """Input-vs-output scatter; non-OK rows are drawn as crosses at the minimum."""
    fig.clear()
    ax = fig.add_subplot(111)
    ok = np.isfinite(y) if status is None else (np.asarray(status) == 0) & np.isfinite(y)
    ax.scatter(x[ok], y[ok], s=14, color="#1d3557")
    if (~ok).any():
        lo = np.nanmin(y[ok]) if ok.any() else 0.0
        ax.scatter(x[~ok], np.full((~ok).sum(), lo), marker="x", color="#d62828", label="not OK")
        ax.legend(fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
