"""Hopf-onset study: linear-stability Re_c over the geometry/inflow box + unsteady confirmation.

Usage (each subcommand is resumable; results under docs/results/onset/):
  uv run python scripts/onset.py ref                 # reference geometry, levels 0 and 1
  uv run python scripts/onset.py map [--procs 3]     # corners + LHS + 1-D cuts, level 0
  uv run python scripts/onset.py validate [--procs 1]# unsteady growth rates vs linear theory
  uv run python scripts/onset.py aggregate           # write onset.json, figures
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import time
from itertools import product
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "results" / "onset"
FIG = Path(__file__).resolve().parents[1] / "docs" / "figures" / "onset"
NAMES = ["radius", "yc", "inflow_asym", "aspect", "angle"]
LO = np.array([0.04, 0.18, -0.2, 0.7, -np.pi / 8])
HI = np.array([0.06, 0.22, 0.2, 1.4, np.pi / 8])
REF = np.array([0.05, 0.20, 0.0, 1.0, 0.0])


def design() -> list[dict]:
    pts: list[tuple[str, np.ndarray]] = [("center", REF)]
    for i, c in enumerate(product([0, 1], repeat=5)):
        pts.append((f"corner{i:02d}", np.where(np.array(c) == 1, HI, LO)))
    from scipy.stats import qmc

    for i, u in enumerate(qmc.LatinHypercube(d=5, seed=7).random(30)):
        pts.append((f"lhs{i:02d}", LO + u * (HI - LO)))
    for j, nm in enumerate(NAMES):
        for f in (0.0, 0.25, 0.75, 1.0):
            x = REF.copy()
            x[j] = LO[j] + f * (HI[j] - LO[j])
            pts.append((f"cut_{nm}_{f:g}", x))
    return [{"id": k, **dict(zip(NAMES, map(float, x), strict=True))} for k, x in pts]


def _find_Re_c(pr) -> dict:
    for lo, hi in ((30.0, 90.0), (15.0, 30.0), (90.0, 250.0)):
        r = pr.critical_Re(lo, hi, xtol=0.05)
        if np.isfinite(r["Re_c"]):
            return r
    return r


def compute_point(args: tuple[dict, int]) -> dict:
    from ufe.ns.stability import StabilityProblem, geometry_from_params

    p, level = args
    t0 = time.perf_counter()
    out = {**p, "level": level}
    try:
        g = geometry_from_params(p["radius"], p["aspect"], p["yc"], p["angle"])
        pr = StabilityProblem(level, g, p["inflow_asym"])
        r = _find_Re_c(pr)
        out["Re_c"] = float(r["Re_c"])
        out["St_c"] = float(r["St_c"])
        out["extent_ratio"] = pr.extent_ratio()
        out["Re_c_actual_extent"] = out["Re_c"] * pr.extent_ratio()
        out["status"] = "ok" if np.isfinite(out["Re_c"]) else "no_bracket"
    except Exception as exc:  # noqa: BLE001 - record, never crash the pool
        out["status"] = f"error: {exc!r}"[:200]
    out["wall_time"] = time.perf_counter() - t0
    return out


def run_map(procs: int, level: int, fname: str, ids: list[str] | None = None) -> None:
    f = OUT / fname
    done = set()
    if f.exists():
        done = {json.loads(line)["id"] for line in f.read_text().splitlines() if line.strip()}
    todo = [(p, level) for p in design() if p["id"] not in done and (ids is None or p["id"] in ids)]
    print(f"{len(todo)} points to do ({len(done)} done)", flush=True)
    with Pool(procs, maxtasksperchild=1) as pool, f.open("a") as fh:
        for r in pool.imap_unordered(compute_point, todo):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r["id"], r.get("Re_c"), r["status"], f"{r['wall_time']:.0f}s", flush=True)


def run_ref() -> None:
    res = {}
    for level in (0, 1):
        res[f"level{level}"] = compute_point(
            ({"id": "center", **dict(zip(NAMES, REF, strict=True))}, level)
        )
        print(res[f"level{level}"], flush=True)
    (OUT / "ref.json").write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------- unsteady confirmation


def growth_run(Re: float) -> dict:
    """Level-0 unsteady run with a small perturbation; fit the C_L envelope growth rate."""
    from ufe.dfg.case import DFGConfig
    from ufe.dfg.steady import run_steady
    from ufe.dfg.unsteady import run_unsteady

    nu = 0.1 / Re
    t_end = 40.0 if Re < 56 else 25.0
    cfg = DFGConfig(
        level=0, U_max=1.5, nu=nu, mode="unsteady", t_end=t_end,
        extra={"perturb": 0.02, "amp_min": 1e3, "steady_eps": 1e-30},
    )  # fmt: skip
    t0 = time.perf_counter()
    cls = run_steady(cfg.replace(mode="steady", extra={})).scalars["C_L"]
    res = run_unsteady(cfg)
    h = res.info["history"]
    t, d = h["t"], h["C_L"] - cls
    # local extrema of the deviation
    k = np.flatnonzero((d[1:-1] - d[:-2]) * (d[2:] - d[1:-1]) <= 0) + 1
    te, ae = t[k], np.abs(d[k])
    np.savez_compressed(OUT.parents[2] / "runs" / f"onset_hist_Re{Re:g}.npz", t=t, d=d, cls=cls)
    late = te > 0.7 * t[-1]
    sat = float(np.max(ae[late])) if late.any() else float(np.max(ae))
    mask = (te > 3.0) & (ae > 1e-9) & (ae < 0.3 * sat if Re > 47 else ae > 0)
    rate = float("nan")
    if mask.sum() >= 4:
        rate = float(np.polyfit(te[mask], np.log(ae[mask]), 1)[0])
    # frequency from late zero crossings of the deviation
    sel = t > t[-1] * 0.5
    zc = np.flatnonzero(d[sel][:-1] * d[sel][1:] < 0)
    St = float("nan")
    if zc.size >= 3:
        tz = t[sel][zc]
        St = float(0.1 / (2 * np.mean(np.diff(tz))))
    return {
        "Re": Re, "growth_rate": rate, "St_late": St, "C_L_amp_final": sat,
        "status": res.status.name,
        "wall_time": time.perf_counter() - t0, "n_peaks_fit": int(mask.sum()),
    }  # fmt: skip


def refit_growth(Re: float) -> float:
    """Growth rate of the C_L-deviation envelope from the saved history (offline refit)."""
    z = np.load(OUT.parents[2] / "runs" / f"onset_hist_Re{Re:g}.npz")
    t, d = z["t"], z["d"]
    k = np.flatnonzero((d[1:-1] - d[:-2]) * (d[2:] - d[1:-1]) <= 0) + 1
    te, ae = t[k], np.abs(d[k])
    sat = float(np.max(ae[te > 0.7 * t[-1]]))
    if Re < 49:  # decaying: skip the initial transient, stay above the solver noise floor
        m = (te > 6.0) & (ae > 1e-5)
    else:  # growing: linear stage only
        m = (te > 3.0) & (ae > 1e-5) & (ae < 0.2 * sat)
    return float(np.polyfit(te[m], np.log(ae[m]), 1)[0]) if m.sum() >= 4 else float("nan")


def run_validate(procs: int) -> None:
    from ufe.ns.stability import StabilityProblem

    res = [float(r) for r in (44, 48, 52, 58, 66)]
    f = OUT / "validate.jsonl"
    done = (
        {json.loads(line)["Re"] for line in f.read_text().splitlines() if line.strip()}
        if f.exists()
        else set()
    )
    todo = [r for r in res if r not in done]
    with Pool(procs) as pool, f.open("a") as fh:
        for r in pool.imap_unordered(growth_run, todo):
            pr = StabilityProblem(0)
            lin = pr.analyse(r["Re"], k=4)
            r["linear_sigma"], r["linear_St"], r["linear_time"] = (
                lin.sigma_max,
                lin.St,
                lin.wall_time,
            )
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r, flush=True)


def _read(name: str) -> list[dict]:
    f = OUT / name
    if not f.exists():
        return []
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()]


def aggregate() -> None:
    """Write onset.json (+ summary) and the figures from the JSONL results."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m0 = [r for r in _read("map_level0.jsonl") if r["status"] == "ok"]
    m1 = [r for r in _read("map_level1.jsonl") if r["status"] == "ok"]
    val = sorted(_read("validate.jsonl"), key=lambda r: r["Re"])
    for r in val:
        r["growth_rate_run"] = r["growth_rate"]
        with contextlib.suppress(FileNotFoundError):
            r["growth_rate"] = refit_growth(r["Re"])
    ref = json.loads((OUT / "ref.json").read_text()) if (OUT / "ref.json").exists() else {}
    rc = np.array([r["Re_c"] for r in m0])
    ra = np.array([r["Re_c_actual_extent"] for r in m0])
    center = next(r for r in m0 if r["id"] == "center")
    margin = 1.25
    sup = [r for r in val if r["Re"] >= 52 and r["C_L_amp_final"] > 0.05]
    landau = None
    if len(sup) >= 2:  # Hopf normal form: A^2 = a (Re - Re_c) for the saturated amplitude
        a, b = np.polyfit([r["Re"] for r in sup], [r["C_L_amp_final"] ** 2 for r in sup], 1)
        landau = {"Re_c_unsteady": float(-b / a), "Re_used": [r["Re"] for r in sup]}
    out = {
        "status": "complete",
        "Re_c_reference": center["Re_c"],
        "St_c_reference": center["St_c"],
        "Re_c_reference_level1": ref.get("level1", {}).get("Re_c"),
        "Re_c_min_over_box": float(rc.min()),
        "Re_c_max_over_box": float(rc.max()),
        "Re_c_min_over_box_actual_extent": float(ra.min()),
        "Re_c_max_over_box_actual_extent": float(ra.max()),
        "safety_margin_factor": margin,
        "recommended_min_Re_for_periodic_study": float(np.ceil(margin * rc.max() / 5.0) * 5.0),
        "recommended_max_Re_for_steady_study": float(np.floor(0.9 * rc.min() / 5.0) * 5.0),
        "convention": "Re = U_mean * 0.1 / nu (DFG, D_ref = 0.1); *_actual_extent uses the "
        "obstacle cross-stream extent 2*y_extent",
        "n_samples": len(m0),
        "samples": m0,
        "level1_samples": m1,
        "validation": val,
        "landau_fit": landau,
    }
    (OUT / "onset.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k not in ("samples", "level1_samples", "validation")})

    # figure 1: 1-D cuts
    fig, ax = plt.subplots(1, 5, figsize=(15, 3), sharey=True)
    for j, nm in enumerate(NAMES):
        pts = [r for r in m0 if r["id"] == "center" or r["id"].startswith(f"cut_{nm}_")]
        pts.sort(key=lambda r: r[nm])
        ax[j].plot([r[nm] for r in pts], [r["Re_c"] for r in pts], "o-", label="D_ref")
        ax[j].plot(
            [r[nm] for r in pts],
            [r["Re_c_actual_extent"] for r in pts],
            "s--",
            label="actual extent",
        )
        ax[j].set_xlabel(nm)
    ax[0].set_ylabel("Re_c")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "cuts.png", dpi=130)
    plt.close(fig)
    # figure 2: Re_c over LHS+corners vs each parameter
    fig, ax = plt.subplots(1, 5, figsize=(15, 3), sharey=True)
    for j, nm in enumerate(NAMES):
        ax[j].scatter(
            [r[nm] for r in m0], rc, s=12, c=[r["inflow_asym"] for r in m0], cmap="coolwarm"
        )
        ax[j].set_xlabel(nm)
    ax[0].set_ylabel("Re_c (D_ref)")
    fig.tight_layout()
    fig.savefig(FIG / "scatter.png", dpi=130)
    plt.close(fig)
    # figure 3: validation
    if val:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        ax[1].plot([r["Re"] for r in val], [r["C_L_amp_final"] ** 2 for r in val], "s")
        ax[1].set_xlabel("Re")
        ax[1].set_ylabel("late |C_L - C_L,steady|^2")
        ax[1].axvline(center["Re_c"], c="grey", ls=":")
        ax = ax[0]
        ax.plot([r["Re"] for r in val], [r["linear_sigma"] for r in val], "o-", label="linear")
        ax.plot([r["Re"] for r in val], [r["growth_rate"] for r in val], "s", label="unsteady fit")
        ax.axhline(0, c="k", lw=0.5)
        ax.axvline(center["Re_c"], c="grey", ls=":")
        ax.set_xlabel("Re")
        ax.set_ylabel("growth rate")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG / "validation.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ref", "map", "map1", "validate", "aggregate"])
    ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    if a.cmd == "ref":
        run_ref()
    elif a.cmd == "map":
        run_map(a.procs, 0, "map_level0.jsonl")
    elif a.cmd == "map1":  # level-1 check on centre, cuts' extremes
        run_map(
            a.procs,
            1,
            "map_level1.jsonl",
            ids=[
                "center",
                "corner00",
                "corner31",
                "cut_radius_0",
                "cut_radius_1",
                "cut_yc_0",
                "cut_yc_1",
                "cut_aspect_0",
                "cut_aspect_1",
            ],
        )
    elif a.cmd == "validate":
        run_validate(a.procs)
    else:
        aggregate()
