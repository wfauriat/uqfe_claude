"""Field and geometry plots (matplotlib ``Figure`` objects only; Agg-safe, no pyplot state).

All functions take an existing ``Figure`` (e.g. from a Qt canvas), clear it, draw, and return it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle

ZOOMS: dict[str, tuple[float, float, float, float] | None] = {
    "full": None,  # whole channel
    "near obstacle": (0.0, 0.05, 0.75, 0.36),
    "wake": (0.15, 0.05, 1.3, 0.36),
}


def _as_tri(tri: Any) -> Any:
    return tri.triangulation() if hasattr(tri, "triangulation") else tri


def _zoom_box(zoom: Any) -> tuple[float, float, float, float] | None:
    if zoom is None:
        return None
    if isinstance(zoom, str):
        return ZOOMS[zoom]
    return tuple(float(v) for v in zoom)  # type: ignore[return-value]


def plot_field(
    fig: Figure,
    tri: Any,
    values: np.ndarray,
    *,
    cmap: str = "viridis",
    levels: int | np.ndarray = 24,
    symmetric: bool = False,
    isolines: int | bool = False,
    mesh_overlay: bool = False,
    zoom: str | tuple[float, float, float, float] | None = None,
    obstacle_outline: np.ndarray | None = None,
    streamlines: dict[str, np.ndarray] | None = None,
    title: str = "",
    label: str = "",
    vlim: tuple[float, float] | None = None,
) -> Figure:
    """Filled contour of nodal ``values`` on the (refined) triangulation ``tri``.

    ``symmetric`` centres the limits at 0 (use with a diverging map, e.g. vorticity); ``isolines``
    overlays that many contour lines (``True`` = 12); ``streamlines`` is the dict of
    ``results.streamline_grid``; ``obstacle_outline`` an (n, 2) polygon drawn over the contours.
    """
    t = _as_tri(tri)
    v = np.asarray(values, float)
    fig.clear()
    ax = fig.add_subplot(111)
    finite = v[np.isfinite(v)]
    lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
    if vlim is not None:
        lo, hi = vlim
    elif symmetric:
        m = max(abs(lo), abs(hi)) or 1.0
        lo, hi = -m, m
    if hi <= lo:
        hi = lo + 1e-12
    lv = np.linspace(lo, hi, int(levels) + 1) if np.isscalar(levels) else np.asarray(levels)
    cs = ax.tricontourf(t, v, levels=lv, cmap=cmap, extend="both")
    cb = fig.colorbar(cs, ax=ax, pad=0.01, fraction=0.04)
    if label:
        cb.set_label(label)
    if isolines:
        n = 12 if isolines is True else int(isolines)
        ax.tricontour(t, v, levels=np.linspace(lo, hi, n + 2)[1:-1], colors="k", linewidths=0.4)
    if mesh_overlay:
        ax.triplot(t, color="k", linewidth=0.15, alpha=0.6)
    if streamlines is not None:
        u = np.ma.masked_invalid(streamlines["u"])
        w = np.ma.masked_invalid(streamlines["v"])
        try:
            ax.streamplot(streamlines["x"], streamlines["y"], u, w, color="w", linewidth=0.6,
                          density=1.6, arrowsize=0.7)  # fmt: skip
        except (ValueError, IndexError):  # degenerate grid / all masked
            pass
    if obstacle_outline is not None and len(obstacle_outline):
        ax.add_patch(Polygon(obstacle_outline, closed=True, fc="0.85", ec="k", lw=0.8, zorder=5))
    ax.add_patch(Rectangle((0, 0), 2.2, 0.41, fc="none", ec="k", lw=0.8, zorder=6))
    box = _zoom_box(zoom)
    if box is None:
        box = (0.0, 0.0, 2.2, 0.41)
    ax.set_xlim(box[0], box[2])
    ax.set_ylim(box[1], box[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if title:
        ax.set_title(title)
    return fig


def plot_geometry_preview(fig: Figure, preview: Any, *, show_mesh: bool = False) -> Figure:
    """Channel with obstacle (+ optional morphed mesh) and the inflow profile u(y)."""
    fig.clear()
    gs = fig.add_gridspec(1, 2, width_ratios=[5, 1], wspace=0.08)
    ax = fig.add_subplot(gs[0, 0])
    axu = fig.add_subplot(gs[0, 1], sharey=ax)
    x0, y0, x1, y1 = preview.channel
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#eef4fb", ec="k", lw=1.0))
    if show_mesh and preview.points is not None:
        ax.triplot(preview.points[:, 0], preview.points[:, 1], preview.triangles, color="0.4",
                   linewidth=0.25)  # fmt: skip
    if len(preview.outline):
        ax.add_patch(
            Polygon(preview.outline, closed=True, fc="#c0392b" if not preview.valid else "0.75",
                    ec="k", lw=0.9, zorder=5, alpha=0.8 if not preview.valid else 1.0)
        )  # fmt: skip
    ax.set_xlim(x0 - 0.02, x1 + 0.02)
    ax.set_ylim(y0 - 0.02, y1 + 0.02)
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    if not preview.valid:
        ax.set_title(preview.message or "invalid geometry", color="#c0392b", fontsize=9)
    axu.plot(preview.inflow_u, preview.inflow_y, color="C0")
    axu.fill_betweenx(preview.inflow_y, 0, preview.inflow_u, color="C0", alpha=0.2)
    axu.set_xlabel("u inflow")
    axu.tick_params(labelleft=False)
    axu.set_xlim(left=0)
    return fig


def plot_line_profile(
    fig: Figure,
    s: np.ndarray,
    values: np.ndarray,
    *,
    label: str = "",
    xlabel: str = "distance along line",
    ylabel: str = "",
    marks: dict[str, float] | None = None,
) -> Figure:
    """Profile along a line (NaN gaps where the line crosses the obstacle); ``marks`` are named
    vertical lines (e.g. ``{"L_a": 0.085}``)."""
    fig.clear()
    ax = fig.add_subplot(111)
    ax.plot(s, values, color="C0", label=label or None)
    ax.axhline(0.0, color="0.7", lw=0.6)
    for name, x in (marks or {}).items():
        ax.axvline(x, color="C3", ls="--", lw=0.8)
        ax.annotate(name, (x, 0.98), xycoords=("data", "axes fraction"), ha="left", va="top",
                    fontsize=8, color="C3")  # fmt: skip
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel or label)
    ax.grid(alpha=0.3)
    if label:
        ax.legend(loc="best", fontsize=8)
    return fig


class FrameArtist:
    """One Gouraud ``tripcolor`` artist updated per frame with ``set_array`` (no contouring).

    ``draw(fig)`` builds the axes once; ``update(i)`` swaps the node values and the time label; the
    caller repaints (``canvas.draw_idle()``). Colour limits are fixed over all frames.
    """

    def __init__(
        self, tri: Any, frames: np.ndarray, t: np.ndarray, vlim: tuple[float, float],
        cmap: str = "viridis", obstacle_outline: np.ndarray | None = None, label: str = "",
        zoom: str | tuple[float, float, float, float] | None = None,
    ) -> None:  # fmt: skip
        self.tri, self.frames, self.t = _as_tri(tri), frames, np.asarray(t, float)
        self.vlim, self.cmap, self.outline = vlim, cmap, obstacle_outline
        self.label, self.zoom = label, zoom
        self.coll: Any = None
        self.text: Any = None

    def draw(self, fig: Figure) -> Figure:
        fig.clear()
        ax = fig.add_subplot(111)
        self.coll = ax.tripcolor(
            self.tri, self.frames[0], shading="gouraud", cmap=self.cmap,
            vmin=self.vlim[0], vmax=self.vlim[1],
        )  # fmt: skip
        cb = fig.colorbar(self.coll, ax=ax, pad=0.01, fraction=0.04)
        if self.label:
            cb.set_label(self.label)
        if self.outline is not None and len(self.outline):
            ax.add_patch(Polygon(self.outline, closed=True, fc="0.85", ec="k", lw=0.8, zorder=5))
        ax.add_patch(Rectangle((0, 0), 2.2, 0.41, fc="none", ec="k", lw=0.8, zorder=6))
        box = _zoom_box(self.zoom) or (0.0, 0.0, 2.2, 0.41)
        ax.set_xlim(box[0], box[2])
        ax.set_ylim(box[1], box[3])
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        self.text = ax.set_title(self._title(0))
        return fig

    def freeze_layout(self, fig: Figure) -> None:
        """Fix the (constrained) layout after a first draw: later frames skip the layout solve."""
        fig.canvas.draw()
        fig.set_layout_engine("none")

    def _title(self, i: int) -> str:
        return f"{self.label}   t = {self.t[i]:.4f}   (frame {i + 1}/{len(self.t)})"

    def update(self, i: int) -> None:
        self.coll.set_array(self.frames[i])
        self.text.set_text(self._title(i))


def export_animation(
    path: str, artist: FrameArtist, fps: int = 15, dpi: int = 80, figsize=(7.0, 3.2)
) -> str:
    """Write the frames of ``artist`` to a GIF (Pillow) or, for ``.mp4``, via ffmpeg if available.

    Uses a private ``Figure``/Agg canvas, so the on-screen player is untouched."""
    from matplotlib.animation import FFMpegWriter, PillowWriter
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    if str(path).lower().endswith(".mp4"):
        if not FFMpegWriter.isAvailable():
            raise RuntimeError("ffmpeg is not available on PATH: export a GIF instead")
        writer: Any = FFMpegWriter(fps=fps)
    else:
        writer = PillowWriter(fps=fps)
    fig = Figure(figsize=figsize, layout="constrained")
    FigureCanvasAgg(fig)
    art = FrameArtist(
        artist.tri, artist.frames, artist.t, artist.vlim, artist.cmap, artist.outline,
        artist.label, artist.zoom,
    )  # fmt: skip
    art.draw(fig)
    with writer.saving(fig, str(path), dpi):
        for i in range(len(art.t)):
            art.update(i)
            writer.grab_frame()
    return str(path)


def ffmpeg_available() -> bool:
    from matplotlib.animation import FFMpegWriter

    return bool(FFMpegWriter.isAvailable())
