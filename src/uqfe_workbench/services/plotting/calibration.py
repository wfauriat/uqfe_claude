"""Calibration plots (matplotlib ``Figure`` objects, no pyplot state, Agg- and Qt-safe).

Corner-plot ellipses: the n-sigma contour of a 2-D Gaussian is ``(x-m)^T C^-1 (x-m) = n^2`` (here
n = 1, 2). Coverage CIs are supplied by the caller (Wilson intervals).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from matplotlib.figure import Figure


def _fig(fig: Figure | None) -> Figure:
    return fig if fig is not None else Figure(figsize=(7, 4.5))


def _tight(fig: Figure) -> None:
    """tight_layout unless the figure already has a layout engine (e.g. constrained)."""
    if fig.get_layout_engine() is None:
        fig.tight_layout()


def trace_plot(
    samples: np.ndarray,
    names: Sequence[str],
    discard: float = 0.0,
    truth: np.ndarray | None = None,
    fig: Figure | None = None,
) -> Figure:
    """Traces per parameter and chain; the first ``discard`` fraction of draws is shaded."""
    fig = _fig(fig)
    fig.clear()
    nch, nd, d = samples.shape
    axs = fig.subplots(d, 1, sharex=True, squeeze=False)[:, 0]
    for j, ax in enumerate(axs):
        for c in range(nch):
            ax.plot(samples[c, :, j], lw=0.6, alpha=0.8)
        if discard > 0:
            ax.axvspan(0, discard * nd, color="0.5", alpha=0.25, label="burn-in")
        if truth is not None:
            ax.axhline(truth[j], color="k", ls="--", lw=1, label="true")
        ax.set_ylabel(names[j])
    axs[-1].set_xlabel("draw")
    _tight(fig)
    return fig


def _ellipse(ax, mean: np.ndarray, cov: np.ndarray, n_sigma: float, **kw) -> None:
    w, v = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 100)
    pts = (v * (n_sigma * np.sqrt(np.maximum(w, 0)))) @ np.vstack([np.cos(t), np.sin(t)])
    ax.plot(mean[0] + pts[0], mean[1] + pts[1], **kw)


def corner_plot(
    flat: np.ndarray,
    names: Sequence[str],
    prior_pdfs: Sequence[Callable] | None = None,
    truth: np.ndarray | None = None,
    laplace_mean: np.ndarray | None = None,
    laplace_cov: np.ndarray | None = None,
    bins: int = 30,
    fig: Figure | None = None,
) -> Figure:
    """1-D marginals (histogram + prior overlay) on the diagonal, hexbin 2-D below it, truth
    marker and Laplace 1/2-sigma ellipses overlaid."""
    fig = _fig(fig)
    fig.clear()
    d = flat.shape[1]
    axs = fig.subplots(d, d, squeeze=False)
    for i in range(d):
        for j in range(d):
            ax = axs[i, j]
            if j > i:
                ax.axis("off")
                continue
            if i == j:
                ax.hist(flat[:, i], bins=bins, density=True, color="C0", alpha=0.6)
                xs = np.linspace(flat[:, i].min(), flat[:, i].max(), 200)
                if prior_pdfs is not None:
                    ax.plot(xs, prior_pdfs[i](xs), color="C1", lw=1, label="prior")
                if laplace_mean is not None and laplace_cov is not None:
                    s = np.sqrt(laplace_cov[i, i])
                    ax.plot(
                        xs,
                        np.exp(-0.5 * ((xs - laplace_mean[i]) / s) ** 2) / (s * np.sqrt(2 * np.pi)),
                        color="C3",
                        lw=1,
                        label="Laplace",
                    )
                if truth is not None:
                    ax.axvline(truth[i], color="k", ls="--", lw=1)
                ax.set_yticks([])
            else:
                ax.hexbin(flat[:, j], flat[:, i], gridsize=bins // 2, cmap="Blues", mincnt=1)
                if laplace_mean is not None and laplace_cov is not None:
                    idx = [j, i]
                    m, C = laplace_mean[idx], laplace_cov[np.ix_(idx, idx)]
                    for ns in (1, 2):
                        _ellipse(ax, m, C, ns, color="C3", lw=1)
                if truth is not None:
                    ax.plot(truth[j], truth[i], "k*", ms=8)
            if i == d - 1:
                ax.set_xlabel(names[j])
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(names[i])
            elif j > 0:
                ax.set_yticklabels([])
    _tight(fig)
    return fig


def rhat_ess_plot(
    names: Sequence[str],
    rhat: np.ndarray,
    ess: np.ndarray,
    threshold: float = 1.01,
    fig: Figure | None = None,
) -> Figure:
    fig = _fig(fig)
    fig.clear()
    a1, a2 = fig.subplots(1, 2)
    x = np.arange(len(names))
    rhat, ess = np.asarray(rhat, float), np.asarray(ess, float)
    a1.bar(x, rhat, color=np.where(rhat > threshold, "C3", "C0"))
    a1.axhline(threshold, color="k", ls="--", lw=1)
    a1.set_ylim(min(0.99, np.nanmin(rhat) - 0.005) if np.isfinite(rhat).any() else 0.99, None)
    a1.set_ylabel("split R-hat")
    a2.bar(x, ess, color="C2")
    a2.set_ylabel("bulk ESS")
    for a in (a1, a2):
        a.set_xticks(x, list(names))
    _tight(fig)
    return fig


def predictive_plot(
    names: Sequence[str],
    observed: np.ndarray,
    noise_std: np.ndarray,
    mean: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    fig: Figure | None = None,
) -> Figure:
    """Posterior predictive (mean, 95 % replicated-data band) against observations (+-2 sigma)."""
    fig = _fig(fig)
    fig.clear()
    axs = fig.subplots(1, len(names), squeeze=False)[0]
    for i, ax in enumerate(axs):
        ax.errorbar(
            [0],
            [mean[i]],
            yerr=[[mean[i] - lo[i]], [hi[i] - mean[i]]],
            fmt="o",
            color="C0",
            capsize=5,
            label="predictive 95 %",
        )
        ax.errorbar(
            [1],
            [observed[i]],
            yerr=[2 * noise_std[i]],
            fmt="s",
            color="C3",
            capsize=5,
            label="observed +-2 sigma",
        )
        ax.set_xticks([0, 1], ["predicted", "observed"])
        ax.set_title(names[i])
    axs[0].legend(fontsize=7)
    _tight(fig)
    return fig


def coverage_plot(
    levels: np.ndarray,
    empirical: np.ndarray,
    ci_lo: np.ndarray,
    ci_hi: np.ndarray,
    names: Sequence[str],
    fig: Figure | None = None,
) -> Figure:
    """Empirical vs nominal coverage per parameter with binomial CI bars."""
    fig = _fig(fig)
    fig.clear()
    ax = fig.subplots()
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="ideal")
    d = empirical.shape[1]
    for j in range(d):
        off = (j - (d - 1) / 2) * 0.01
        ax.errorbar(
            levels + off,
            empirical[:, j],
            yerr=[empirical[:, j] - ci_lo[:, j], ci_hi[:, j] - empirical[:, j]],
            fmt="o-",
            ms=4,
            capsize=3,
            label=names[j],
        )
    ax.set_xlabel("nominal level")
    ax.set_ylabel("empirical coverage")
    ax.legend(fontsize=7)
    _tight(fig)
    return fig


def field_map_plot(
    coords: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    title: str = "",
    fig: Figure | None = None,
) -> Figure:
    """Posterior-predictive field mean and std on scattered nodes (tricontourf)."""
    fig = _fig(fig)
    fig.clear()
    a1, a2 = fig.subplots(1, 2, sharey=True)
    for ax, v, lab in ((a1, mean, "mean"), (a2, std, "std")):
        tc = ax.tricontourf(coords[:, 0], coords[:, 1], v, 20)
        fig.colorbar(tc, ax=ax)
        ax.set_aspect("equal")
        ax.set_title(f"{title} {lab}".strip())
    _tight(fig)
    return fig
