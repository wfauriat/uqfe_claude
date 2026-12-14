"""Plot DFG meshes (levels 0-2 + a morphed example) and print stats/timings."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ufe.mesh.dfg import ObstacleGeometry, make_dfg_mesh, make_reference_mesh  # noqa: E402
from ufe.mesh.quality import mesh_stats  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures"


def _plot(mesh, name: str, title: str) -> None:
    fig, axs = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [1, 2.2]})
    for ax, lim in zip(axs, (None, (0.05, 0.4, 0.0, 0.41)), strict=True):
        ax.triplot(mesh.points[:, 0], mesh.points[:, 1], mesh.triangles, lw=0.25, color="k")
        ax.set_aspect("equal")
        if lim:
            ax.set_xlim(lim[0], lim[1])
            ax.set_ylim(lim[2], lim[3])
    axs[0].set_title(title)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'level':>5} {'time_s':>7} {'nv':>7} {'nt':>7} {'qmin':>6} {'qmean':>6} {'angmin':>7}")
    for lv in (0, 1, 2):
        t = time.perf_counter()
        m = make_reference_mesh(lv)
        dt = time.perf_counter() - t
        s = mesh_stats(m)
        print(
            f"{lv:>5} {dt:7.2f} {s['n_vertices']:7d} {s['n_triangles']:7d} "
            f"{s['min_quality']:6.3f} {s['mean_quality']:6.3f} {s['min_angle_deg']:7.1f}"
        )
        _plot(m, f"mesh_level{lv}.png", f"level {lv}: {s['n_triangles']} triangles")
    g = ObstacleGeometry(0.2, 0.17, 0.0707, 0.0354, np.pi / 5)
    t = time.perf_counter()
    m = make_dfg_mesh(0, g)
    print(
        f"morph level 0: {time.perf_counter() - t:.3f} s, qmin {mesh_stats(m)['min_quality']:.3f}"
    )
    _plot(m, "mesh_morphed_level0.png", "level 0 morphed (ellipse b/a=0.5, angle 36 deg, yc=0.17)")


if __name__ == "__main__":
    main()
