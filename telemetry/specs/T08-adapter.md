# Task T08-adapter: ufe -> uqkit adapter (scalars + fields + status), pool execution, cost scaling

Context: G1 done; steady solver done (`ufe.dfg.steady.run_steady(config) -> RunResult`); the unsteady
driver `ufe.dfg.unsteady.run_unsteady(config, checkpoint_dir=None) -> RunResult` is being written
concurrently by worker T07 (scalars C_D_max, C_D_mean, C_D_amp, C_L_max, C_L_amp, C_L_rms, St, dp_half,
dp_mean, t_periodic, shedding; fields u_x_mean, u_y_mean, p_mean, u_rms, p_rms, v_h1_amp). Read
`src/ufe/dfg/case.py` (DFGConfig/RunStatus/RunResult contract), `src/ufe/dfg/steady.py`, `src/ufe/dfg/qoi.py`,
`src/ufe/mesh/dfg.py`, `src/uqkit/model.py`, `src/uqkit/study.py`, `src/uqkit/space.py`, `src/uqkit/data.py`.
Rule: `ufe_uq` is the ONLY package importing both ufe and uqkit.

Own these files: `src/ufe_uq/model.py`, `src/ufe_uq/fields.py`, `src/ufe_uq/__init__.py` (exports),
`tests/integration/test_adapter.py`, `scripts/cost_scaling.py`, `docs/verification/cost.md` (written by the
script). Do not edit ufe or uqkit sources; report needed changes.

Required
1. `CylinderModel(level=0, mode="steady"|"unsteady", base=DFGConfig(...), fields=(...), checkpoint_dir=None)`
   picklable, `__call__(params: dict[str, float]) -> uqkit.model.ModelResult`. Parameter names mapped onto
   DFGConfig (document them): `U_max`, `nu`, `Re` (alternative to U_max: U_max = 1.5·Re·nu/D), `inflow_asym`,
   `xc`, `yc`, `radius` (circle: a = b = radius), `aspect` (b/a at fixed area of a circle of `radius`, or of the
   reference radius 0.05 if radius absent: a = r/sqrt(aspect), b = r*sqrt(aspect)), `angle`, `dt`, `t_end`;
   unknown names -> ValueError. Status mapping RunStatus -> uqkit Status by integer code; exceptions inside the
   solver -> Status.ERROR with traceback (never NaN flagged OK); invalid geometry -> INVALID_INPUT.
   Scalars: all solver scalars plus `Re`. Fields: by default u_x, u_y, p (steady) or the phase-independent
   fields (unsteady); add the derived `speed` = |u| at P2 nodes and `vorticity` (P1 or P2 nodal, by L2
   projection or nodal averaging — document) if cheap. info: wall time, config hash, n_dofs, status message.
2. `field_weights(name)`: FE mass matrix on the REFERENCE geometry of the level (P2 scalar mass for u-type
   fields, P1 mass for p-type fields; cached), so uqkit's weighted POD uses the FE inner product (SPEC U-d).
   Document why the reference geometry is used (fixed topology, fields compared node-to-node; the morphing
   is a smooth map; state this as an approximation). Also `node_coordinates(name)` (reference) for plotting.
3. Works in a process pool: run a `uqkit.study.Study` with 4 workers on 8 level-0 steady samples in the test;
   corner-of-box failures (e.g. obstacle touching the wall, or a forced non-convergence via tiny
   max iterations through base.extra) are recorded with their status and do not break the study (SPEC §5
   robustness).
4. `scripts/cost_scaling.py`: measured cost per level-0 steady run (median over ~10 samples across the box)
   and throughput vs number of worker processes (1, 2, 4, 8, 12, 14) on ~28 samples; same for level 1 with
   fewer samples; set BLAS/OMP threads to 1 per worker. If `run_unsteady` exists and works, also measure one
   level-0 unsteady 2D-2 run. Write `docs/verification/cost.md` (tables + the implied size of a one-day study).
Fast tests < 20 s (use level 0 and few samples); longer benchmarks only in the script.
You are a worker in a multi-agent build of a Python repository at /home/ai-user/Documents/Sandbox/uqfe_claude
(two packages: `ufe`, an owned 2D finite-element Navier–Stokes solver for the DFG cylinder benchmark; `uqkit`,
a solver-independent UQ library). Other workers are editing other parts of the repo IN PARALLEL in the same
working tree. Read first: `SPEC_HIGH_LEVEL.md` (the overall brief, especially §2 ground rules) and
`docs/DESIGN.md` (frozen layout and contracts). Do NOT read SPEC_DETAILED.md if it exists.

Hard rules
- Environment: `uv` project, Python 3.13. Run things with `uv run python ...`, `uv run pytest <your test paths>`,
  `uv run ruff check <your paths>` and `uv run ruff format <your paths>`. Do NOT edit pyproject.toml, uv.lock,
  .claude/, telemetry/, CLAUDE.md, or files owned by other tasks (listed below). If you believe a dependency or a
  shared-contract change is needed, do not make it: say so in your final report.
- Allowed libraries: numpy, scipy (sparse, sparse.linalg incl. splu/spsolve/ARPACK, linalg, optimize, special,
  stats for marginal distribution functions, stats.qmc, spatial incl. Delaunay/cKDTree), matplotlib (figures only).
  scikit-learn ONLY inside tests as an oracle. Forbidden: any FE/CFD framework, mesher, UQ library.
- Code style: vectorised numpy (no Python loops over mesh elements or samples in hot paths), type hints,
  module docstrings citing sources for any literature formula/constant, ruff-clean (line length 100).
- Tests: put them under the test directory named in your task; they must be fast (your whole test file set
  well under ~20 s total). Anything longer goes behind `@pytest.mark.slow` or into a script under `scripts/`.
- Only run YOUR tests (other workers' code may be mid-edit). Do not run git commands that modify state
  (no commit, no checkout, no stash); the coordinator commits.
- Finish with a concise report (≤ 300 words): files created, public API, test results (counts, runtime),
  measured numbers (convergence orders, timings), known limitations, and anything you need from others.
