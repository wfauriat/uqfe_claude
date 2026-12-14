"""Phase-sync the two solvers' speed histories and compose a stacked GIF (same colour map/limits).

    uv run python scripts/probe_compare/compose_gif.py runs/probe_compare/ours.npz \
        runs/probe_compare/sibling.npz docs/figures/probe_compare

Sync: for each solver, C_L maxima inside its recorded window give its own period T. Phase k of N is
the time t0 + k*T/N after a C_L maximum t0, with linear interpolation between snapshots, so both
panels show the same phase of their own shedding cycle (the solvers' periods differ slightly).
Post-processing is identical for both: P2 nodal speed |u| mapped linearly onto one regular grid
(P2 sub-triangulation, barycentric weights computed once), obstacle masked, one colour scale.
"""

import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

HERE = pathlib.Path(__file__).parent
CASE = json.loads((HERE / "case.json").read_text())
N_PHASE = 60
NX, NY = 880, 164  # dx = dy = 0.0025


def grid_weights(points, triangles, X, Y):
    tri = Triangulation(points[:, 0], points[:, 1], triangles)
    finder = tri.get_trifinder()
    idx = finder(X.ravel(), Y.ravel())
    inside = idx >= 0
    t = triangles[idx[inside]]
    p = points[t]  # (m, 3, 2)
    x, y = X.ravel()[inside], Y.ravel()[inside]
    d = (p[:, 1, 1] - p[:, 2, 1]) * (p[:, 0, 0] - p[:, 2, 0]) + (p[:, 2, 0] - p[:, 1, 0]) * (
        p[:, 0, 1] - p[:, 2, 1]
    )
    l0 = (
        (p[:, 1, 1] - p[:, 2, 1]) * (x - p[:, 2, 0]) + (p[:, 2, 0] - p[:, 1, 0]) * (y - p[:, 2, 1])
    ) / d
    l1 = (
        (p[:, 2, 1] - p[:, 0, 1]) * (x - p[:, 2, 0]) + (p[:, 0, 0] - p[:, 2, 0]) * (y - p[:, 2, 1])
    ) / d
    w = np.stack([l0, l1, 1 - l0 - l1], axis=1)
    return inside, t, w


def phase_frames(d, X, Y):
    t_snap, speed = d["t"], d["speed"]
    ht, hcl = d["hist_t"], d["hist_cl"]
    # Period from all C_L maxima in the last 2 s of the per-step history (periodic regime);
    # then each phase time is folded back into the snapshot window by whole periods
    # (the window is longer than T).
    sel = ht >= ht[-1] - 2.0
    tt, cl = ht[sel], hcl[sel]
    k = np.where((cl[1:-1] > cl[:-2]) & (cl[1:-1] >= cl[2:]))[0] + 1
    tmax = []
    for i in k:  # parabolic refinement of each C_L maximum
        y0, y1, y2 = cl[i - 1], cl[i], cl[i + 1]
        den = y0 - 2 * y1 + y2
        tmax.append(tt[i] + (0.5 * (y0 - y2) / den if den else 0.0) * (tt[i + 1] - tt[i]))
    tmax = np.array(tmax)
    if len(tmax) < 3:
        raise SystemExit(f"{d['solver']}: fewer than 3 C_L maxima in the last 2 s")
    T = float(np.mean(np.diff(tmax)))
    t0 = float(tmax[-1])
    cl_amp = float(np.ptp(cl[tt >= tt[-1] - T]) / 2)
    inside, tri, w = grid_weights(d["points"], d["triangles"], X, Y)
    out = []
    for j in range(N_PHASE):
        tj = t0 + j * T / N_PHASE
        tj -= np.floor((tj - t_snap[0]) / T) * T  # fold into [t_snap[0], t_snap[0] + T)
        i = min(np.searchsorted(t_snap, tj) - 1, len(t_snap) - 2)
        a = (tj - t_snap[i]) / (t_snap[i + 1] - t_snap[i])
        f = (1 - a) * speed[i] + a * speed[i + 1]
        g = np.full(X.size, np.nan)
        g[inside] = np.einsum("mk,mk->m", f[tri], w)
        out.append(g.reshape(X.shape))
    u_mean = 2 * CASE["U_max"] / 3
    return np.array(out), T, 0.1 / (T * u_mean), cl_amp


def ellipse():
    s = np.linspace(0, 2 * np.pi, 200)
    th = np.deg2rad(CASE["angle_deg"])
    x, y = CASE["a"] * np.cos(s), CASE["b"] * np.sin(s)
    return CASE["xc"] + np.cos(th) * x - np.sin(th) * y, CASE["yc"] + np.sin(th) * x + np.cos(
        th
    ) * y


def main():
    f_ours, f_sib, outdir = sys.argv[1], sys.argv[2], pathlib.Path(sys.argv[3])
    outdir.mkdir(parents=True, exist_ok=True)
    xs = np.linspace(0, 2.2, NX)
    ys = np.linspace(0, 0.41, NY)
    X, Y = np.meshgrid(xs, ys)
    runs = []
    for f, dt_key in ((f_ours, "dt_ours"), (f_sib, "dt_sibling")):
        d = dict(np.load(f, allow_pickle=True))
        frames, T, St, clamp = phase_frames(d, X, Y)
        runs.append(
            dict(
                name=str(d["solver"]),
                level=str(d["level"]),
                n_tri=int(d["n_tri"]),
                dt=CASE[dt_key],
                frames=frames,
                T=T,
                St=St,
                cl_amp=clamp,
                wall=float(d["wall"]),
            )
        )
    vmax = float(np.nanpercentile(np.concatenate([r["frames"].ravel() for r in runs]), 99.9))
    ex, ey = ellipse()
    fig, axes = plt.subplots(2, 1, figsize=(11, 5.0), constrained_layout=True)
    ims = []
    for ax, r in zip(axes, runs, strict=True):
        im = ax.imshow(
            r["frames"][0],
            origin="lower",
            extent=(0, 2.2, 0, 0.41),
            cmap="viridis",
            vmin=0.0,
            vmax=vmax,
            interpolation="bilinear",
        )
        ax.fill(ex, ey, color="0.75", ec="k", lw=0.6)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
        ax.set_yticks([0, 0.2, 0.4])
        ax.set_title(
            f"{r['name']}  ·  mesh {r['level']} ({r['n_tri']:,} P2 tri), dt = {r['dt']:.2e}  ·  "
            f"St = {r['St']:.4f}, C_L amp = {r['cl_amp']:.3f}",
            fontsize=9,
            loc="left",
        )
        ims.append(im)
    cb = fig.colorbar(ims[0], ax=axes, shrink=0.9, pad=0.01)
    cb.set_label("|u|  (same scale for both)")
    sup = fig.suptitle("", fontsize=10)

    def update(j):
        for im, r in zip(ims, runs, strict=True):
            im.set_data(r["frames"][j])
        sup.set_text(
            f"Re = 100, ellipse b/a = 0.8 rotated {CASE['angle_deg']:.0f}°  ·  "
            f"phase {j / N_PHASE:.2f} of each "
            "solver's own shedding period (0 = C_L maximum)"
        )
        return ims

    update(0)
    fig.savefig(outdir / "speed_phase0.png", dpi=110)
    FuncAnimation(fig, update, frames=N_PHASE, blit=False).save(
        outdir / "speed_sync.gif", writer=PillowWriter(fps=20), dpi=90
    )
    summary = {
        k: [{kk: vv for kk, vv in r.items() if kk != "frames"} for r in runs] for k in ("runs",)
    }
    summary["vmax"] = vmax
    summary["case"] = CASE
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    for r in runs:
        print(
            f"{r['name']}: T = {r['T']:.4f} s, St = {r['St']:.4f}, "
            f"C_L amp = {r['cl_amp']:.3f}, wall {r['wall']:.0f}s"
        )
    print(f"wrote {outdir}/speed_sync.gif, speed_phase0.png, summary.json (vmax = {vmax:.3f})")


if __name__ == "__main__":
    main()
