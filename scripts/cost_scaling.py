"""Cost per run and pool throughput for the ufe_uq adapter -> docs/verification/cost.md.

Usage: uv run python scripts/cost_scaling.py [--quick]
Samples are a scrambled Sobol design over the validity box (Re, yc, radius, aspect, angle).
Worker processes use 1 BLAS/OMP thread (set by uqkit.study and here).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402
from scipy.stats import qmc  # noqa: E402

from ufe.dfg.case import DFGConfig  # noqa: E402
from ufe_uq import CylinderModel  # noqa: E402
from uqkit.model import Status  # noqa: E402
from uqkit.space import Parameter, ParameterSpace, Uniform  # noqa: E402
from uqkit.study import Study  # noqa: E402

BOX = {"Re": (10.0, 40.0), "yc": (0.15, 0.25), "radius": (0.035, 0.065),
       "aspect": (0.5, 2.0), "angle": (-np.pi / 4, np.pi / 4)}  # fmt: skip
SPACE = ParameterSpace([Parameter(k, Uniform(*v)) for k, v in BOX.items()])


def design(n: int, seed: int = 0) -> np.ndarray:
    u = qmc.Sobol(len(BOX), scramble=True, seed=seed).random(n)
    lo, hi = np.array(list(BOX.values())).T
    return lo + u * (hi - lo)


def per_run(model: CylinderModel, n: int) -> tuple[float, int]:
    X = design(n, seed=1)
    times, ok = [], 0
    for p in SPACE.as_dicts(X):
        t0 = time.perf_counter()
        r = model(p)
        times.append(time.perf_counter() - t0)
        ok += r.status == Status.OK
    return float(np.median(times)), ok


def throughput(model: CylinderModel, n: int, workers: list[int]) -> dict[int, float]:
    X = design(n, seed=2)
    out = {}
    for w in workers:
        with tempfile.TemporaryDirectory() as tmp:
            st = Study(model, SPACE, tmp, model_id=f"cost-{w}")
            t0 = time.perf_counter()
            st.run(X, n_workers=w, progress=False)
            out[w] = n / (time.perf_counter() - t0)
        print(f"  workers={w}: {out[w]:.3f} runs/s", flush=True)
    return out


def table(tp: dict[int, float]) -> list[str]:
    t1 = tp[min(tp)]
    rows = ["| workers | runs/s | speed-up | efficiency |", "|---|---|---|---|"]
    for w, v in tp.items():
        rows.append(f"| {w} | {v:.3f} | {v / t1:.2f} | {v / t1 / w:.2f} |")
    return rows


def main() -> None:
    quick = "--quick" in sys.argv
    workers = [1, 2, 4] if quick else [1, 2, 4, 8, 12, 14]
    lines = ["# Cost scaling of the ufe_uq adapter", "",
             f"Machine: {os.cpu_count()} logical CPUs; 1 BLAS/OMP thread per process. "
             "Design: Sobol over Re, yc, radius, aspect, angle (validity box).", ""]  # fmt: skip
    best: dict[int, float] = {}
    for level, n_med, n_tp in ((0, 10, 8 if quick else 28), (1, 4, 6 if quick else 14)):
        model = CylinderModel(level=level)
        print(f"level {level}: single-run cost", flush=True)
        med, ok = per_run(model, n_med)
        lines += [f"## Level {level}, steady", "",
                  f"Median wall time per run (serial, {n_med} samples, {ok} OK): "
                  f"**{med:.2f} s**.", "",
                  f"Throughput ({n_tp} samples per worker count):", ""]  # fmt: skip
        tp = throughput(model, n_tp, [w for w in workers if w <= max(1, n_tp)])
        lines += table(tp) + [""]
        best[level] = max(tp.values())
    # unsteady
    try:
        from ufe.dfg import unsteady  # noqa: F401

        t0 = time.perf_counter()
        r = CylinderModel(level=0, mode="unsteady", base=DFGConfig(U_max=1.5))({})
        dt = time.perf_counter() - t0
        lines += ["## Level 0, unsteady (DFG 2D-2)", "",
                  f"One run: **{dt:.0f} s**, status {r.status.name}; "
                  f"scalars {({k: round(v, 4) for k, v in r.scalars.items()})}.", ""]  # fmt: skip
    except ImportError:
        lines += ["## Level 0, unsteady", "", "`ufe.dfg.unsteady` not available when measured.", ""]
    lines += ["## One-day study (24 h wall time, best measured throughput)", "",
              "| level | runs/s | runs per day |", "|---|---|---|"]  # fmt: skip
    lines += [f"| {k} | {v:.3f} | {v * 86400:,.0f} |" for k, v in best.items()]
    out = Path(__file__).resolve().parents[1] / "docs/verification/cost.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
