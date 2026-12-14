"""Surrogate plots: parity, residuals, learning curve, POD energy, mode maps, Sobol, Morris.

Pure matplotlib ``Figure`` functions (no pyplot state, no Qt): ``fn(fig, ...)`` draws into ``fig``.
"""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure
from matplotlib.tri import Triangulation
from scipy.stats import norm


def plot_parity(
    fig: Figure, y: np.ndarray, mean: np.ndarray, std: np.ndarray, name: str = "", z: float = 1.96
) -> None:
    """Predicted vs observed with +-z sigma error bars and the identity line."""
    fig.clear()
    ax = fig.add_subplot(111)
    ax.errorbar(y, mean, yerr=z * np.asarray(std), fmt="o", ms=4, color="#1d3557", ecolor="#a8dadc",
                elinewidth=1, capsize=2)  # fmt: skip
    lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel(f"observed {name}")
    ax.set_ylabel(f"predicted {name} (95 % bars)")


def plot_residual_hist(fig: Figure, z: np.ndarray, bins: int = 12) -> None:
    """Standardised residual histogram against the N(0, 1) density."""
    fig.clear()
    ax = fig.add_subplot(111)
    z = np.asarray(z, float)
    z = z[np.isfinite(z)]
    ax.hist(z, bins=bins, density=True, color="#a8dadc", edgecolor="white")
    g = np.linspace(-4, 4, 200)
    ax.plot(g, norm.pdf(g), color="#e63946", label="N(0, 1)")
    ax.set_xlabel("standardised residual")
    ax.set_ylabel("density")
    ax.legend(fontsize=8)


def plot_learning_curve(fig: Figure, lc: dict) -> None:
    """Q2 (left) and RMSE (right) versus training size, mean +- std over repetitions."""
    fig.clear()
    a1, a2 = fig.subplots(1, 2)
    n = lc["sizes"]
    for ax, key, lab in ((a1, "q2", "Q2"), (a2, "rmse", "RMSE")):
        m, s = lc[f"{key}_mean"][:, 0], lc[f"{key}_std"][:, 0]
        ax.plot(n, m, "o-", color="#1d3557")
        ax.fill_between(n, m - s, m + s, color="#a8dadc", alpha=0.6)
        ax.set_xlabel("training size")
        ax.set_ylabel(lab)


def plot_pod_energy(fig: Figure, cumulative: np.ndarray, n_modes: int | None = None) -> None:
    """Cumulative POD energy with the retained number of modes marked."""
    fig.clear()
    ax = fig.add_subplot(111)
    k = np.arange(1, len(cumulative) + 1)
    ax.semilogy(k, np.clip(1 - np.asarray(cumulative), 1e-16, None), "o-", color="#1d3557")
    if n_modes:
        ax.axvline(n_modes, color="#e63946", ls="--", label=f"{n_modes} modes")
        ax.legend(fontsize=8)
    ax.set_xlabel("mode")
    ax.set_ylabel("1 - cumulative energy")


def plot_field_map(
    fig: Figure,
    nodes: np.ndarray,
    tris: np.ndarray,
    values: np.ndarray,
    title: str = "",
    ax=None,
    cmap: str = "viridis",
    levels: int = 20,
):
    """Filled contour of a nodal field on a triangulation (draws into ``ax`` or the whole fig)."""
    if ax is None:
        fig.clear()
        ax = fig.add_subplot(111)
    tri = Triangulation(nodes[:, 0], nodes[:, 1], tris)
    cs = ax.tricontourf(tri, values, levels=levels, cmap=cmap)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)
    fig.colorbar(cs, ax=ax, shrink=0.8)
    return cs


def plot_mode_maps(
    fig: Figure, nodes: np.ndarray, tris: np.ndarray, modes: np.ndarray, n_show: int = 4
) -> None:
    """First ``n_show`` POD modes as contour maps (2-column grid)."""
    fig.clear()
    k = min(n_show, modes.shape[1])
    axs = fig.subplots((k + 1) // 2, 2 if k > 1 else 1, squeeze=False).ravel()
    for i in range(k):
        plot_field_map(fig, nodes, tris, modes[:, i], f"mode {i + 1}", ax=axs[i], cmap="RdBu_r")
    for ax in axs[k:]:
        ax.set_visible(False)


def plot_mean_std_maps(
    fig: Figure,
    nodes: np.ndarray,
    tris: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray | None = None,
) -> None:
    """Predicted field mean (and, if given, the predictive std map next to it)."""
    fig.clear()
    axs = fig.subplots(1, 2 if std is not None else 1, squeeze=False).ravel()
    plot_field_map(fig, nodes, tris, mean, "surrogate mean", ax=axs[0])
    if std is not None:
        plot_field_map(fig, nodes, tris, std, "predictive std", ax=axs[1], cmap="magma")


def plot_sobol_bars(
    fig: Figure,
    names: list[str],
    S: np.ndarray,
    ST: np.ndarray,
    S_conf: np.ndarray | None = None,
    ST_conf: np.ndarray | None = None,
) -> None:
    """Grouped bars of first-order and total indices with CI whiskers ((2, d) lower/upper)."""
    fig.clear()
    ax = fig.add_subplot(111)
    x = np.arange(len(names))
    for off, v, c, col, lab in (
        (-0.2, S, S_conf, "#1d3557", "first"),
        (0.2, ST, ST_conf, "#e76f51", "total"),
    ):
        err = (
            None
            if c is None
            else np.vstack([np.clip(v - c[0], 0, None), np.clip(c[1] - v, 0, None)])
        )
        ax.bar(x + off, v, 0.4, yerr=err, color=col, label=lab, capsize=3)
    ax.set_xticks(x, names)
    ax.set_ylabel("Sobol index")
    ax.legend(fontsize=8)


def plot_morris(
    fig: Figure,
    names: list[str],
    mu_star: np.ndarray,
    sigma: np.ndarray,
    conf: np.ndarray | None = None,
) -> None:
    """Morris mu*-sigma plane (CI of mu* as horizontal whiskers)."""
    fig.clear()
    ax = fig.add_subplot(111)
    xerr = None if conf is None else np.vstack([mu_star - conf[0], conf[1] - mu_star]).clip(0)
    ax.errorbar(mu_star, sigma, xerr=xerr, fmt="o", color="#1d3557", ecolor="#a8dadc")
    for n, a, b in zip(names, mu_star, sigma, strict=True):
        ax.annotate(n, (a, b), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set_xlabel("mu*")
    ax.set_ylabel("sigma")


def plot_sobol_maps(
    fig: Figure,
    nodes: np.ndarray,
    tris: np.ndarray,
    S: np.ndarray,
    names: list[str],
    title: str = "S",
) -> None:
    """Per-node index maps, one panel per input; S (d, m)."""
    fig.clear()
    d = len(names)
    axs = fig.subplots((d + 1) // 2, 2 if d > 1 else 1, squeeze=False).ravel()
    for i in range(d):
        plot_field_map(fig, nodes, tris, S[i], f"{title}[{names[i]}]", ax=axs[i], cmap="viridis")
    for ax in axs[d:]:
        ax.set_visible(False)
