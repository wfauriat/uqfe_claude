# Task T11-study-unsteady: end-to-end UQ study in the periodic (shedding) regime (G4) + docs/STUDY_UNSTEADY.md

Context: all building blocks exist and are tested (ufe unsteady driver with phase-independent outputs,
`ufe_uq.CylinderModel`, uqkit spaces/DOE/Study/Dataset/weighted POD/GP/PCE/field surrogate/validation/
sensitivity/calibration engines). A sister study in the steady regime is being finished by worker T09
(`scripts/study_steady.py`, `docs/STUDY_STEADY.md`, figures under `docs/figures/steady/`): read it for
structure and reuse its patterns (do not edit it; you may copy helper code into your own files). Worker
T10 is concurrently mapping the shedding onset and will write `docs/results/onset/onset.json`
(field `recommended_min_Re_for_periodic_study`); start with a conservative box and check that file before
the production design; if it is not there yet, run your own quick check (a few level-0 runs at the lowest Re
corners must shed: `shedding == 1`).

Own these files: `scripts/study_unsteady.py` (stages cached/resumable, Study dirs under
`runs/study_unsteady/`), `docs/STUDY_UNSTEADY.md`, figures in `docs/figures/unsteady/`, small tables/JSON
in `docs/results/unsteady/` (< 5 MB committed), fast smoke test `tests/integration/test_study_unsteady_smoke.py`
(< 15 s, synthetic or tiny). CPU budget: up to 8 worker processes now; up to 12 once
`docs/STUDY_STEADY.md` exists (T09 finished).

Study design (justify every choice from measured cost and learning curves)
- Parameters (≥ 3 incl. at least one geometric): Re (or U_max at fixed nu; use the adapter's `Re`
  parameter), radius, yc, inflow_asym; optionally aspect/angle. Box entirely in the periodic regime
  (e.g. Re ∈ [~1.5·Re_c, ~120–150], check), level 0 for training (estimate per-run cost first: pilot of
  ~8 runs; tune `config.extra` K / tolerances / t_max and dt for cost vs convergence of statistics — SPEC §7 Q5:
  show the statistics are converged, e.g. compare K=4 vs K=8 periods on a few corner samples, and that runs
  across the box reach periodicity; failed/non-converged rows recorded and accounted for).
- Phase hazard (SPEC §6.1): demonstrate it — learn an instantaneous snapshot field at a fixed time (from a
  handful of runs at nearby parameters, or from stored end-of-run fields if available) vs the
  phase-independent fields: show the instantaneous one is not learnable (low Q²) and why.
- Outputs: scalars St, C_D_mean, C_D_amp, C_L_amp (or C_L_rms), dp_mean, (C_D_max, C_L_max as in DFG);
  fields u_x_mean, u_y_mean, p_mean, u_rms, v_h1_amp (FE-mass-weighted POD).
- Training designs with learning curves (e.g. n = 16, 32, 64, 128, ~200 within the budget), independent
  test set (≥ 64 runs). GP (Matérn 5/2 ARD) and PCE vs baselines; field surrogates (weighted POD + GP);
  Q² (CV and test), 68/95 % coverage; identify outputs that cannot be learned and explain.
- Sensitivity: Sobol first/total with bootstrap CIs on the best surrogates, Morris on the solver (small r),
  per-node Sobol maps of a field (e.g. u_rms or v_h1_amp); discuss with dimensional analysis (dimensionless
  outputs depend on U and nu only via Re).
- Calibration against a FINER level (no inverse crime): synthetic observations from level-1 runs at a true θ
  (+ noise); observables chosen for identifiability (e.g. St, C_D_mean, C_L_amp, dp_mean, maybe a few
  values of the mean/rms fields); calibrate ≥ 2 parameters including a geometric one; likelihood with
  surrogate variance + a level-0-vs-level-1 discretisation-bias term estimated from paired runs; Laplace +
  MCMC (or SMC) with R̂/ESS; empirical coverage over repeated synthetic truths (e.g. 10–20 level-1 truths,
  launched EARLY in the background since each costs ~5–10 min) compared with nominal 50/80/95 %.
- Report `docs/STUDY_UNSTEADY.md`: box and onset justification, cost per run and throughput used,
  statistics-convergence evidence, designs, tables of CV/test scores for every scalar and field, figures
  (mean/rms/harmonic fields, parity, learning curves, POD energy/modes, Sobol bars and maps, posteriors,
  coverage), phase-hazard demonstration, failed-run accounting, conclusions and limitations.
Total wall time: aim for < ~3 h of computation; start the training-set runs as soon as the pilot fixes the
settings.
Concurrency and CPU budget (important): the machine has 10 physical cores / 20 threads, 16 GB RAM. Other
jobs are running: worker T07's level-2 DFG 2D-2 verification runs (2 processes, do not touch
`scripts/dfg_2d2.py`, `docs/verification/dfg_2d2*`, `src/ufe/ns/unsteady.py`, `src/ufe/dfg/unsteady.py`,
`periodic.py`, `checkpoint.py` — treat ufe/uqkit/ufe_uq sources as READ-ONLY; if you find a bug, work
around it in your own files and report it precisely), and worker T09's steady study (up to 8 processes,
finishing soon). Set OMP/OPENBLAS/MKL threads to 1 per process. Decouple your thinking time from CPU time:
launch long computations early in the background (nohup ... > log 2>&1 &, resumable via uqkit Study
directories / checkpoints under `runs/`, which is git-ignored), and write analysis/plotting/report code while
they run; poll logs only occasionally (cheap commands). Never block on a foreground command for > 10 min.
Useful facts: `ufe.dfg.unsteady.run_unsteady(config, checkpoint_dir=None)` (read its module docstring for
`config.extra` options: K, n_cyc, tol_T, tol_A, amp_min, t_max, solver, refactor_every, perturb, ...;
DEFAULT_DT = {0: 1/200, 1: 1/200, 2: 1/400}); level-0 2D-2 run ≈ 110–140 s single-core from rest, level 1
≈ 400–600 s; DFG 2D-2 on level 1 is inside all reference intervals, level 0 is within ~1–3 %.
`ufe_uq.CylinderModel(level, mode="unsteady", ...)` exposes the unsteady scalars (C_D_max, C_D_mean,
C_D_amp, C_L_max, C_L_amp, C_L_rms, St, dp_half, dp_mean, t_periodic, shedding, Re) and phase-independent
fields (u_x_mean, u_y_mean, p_mean, u_rms, p_rms, v_h1_amp, speed, vorticity) with FE-mass `field_weights`.
Steady solver: `ufe.ns.steady` (SteadyNS / solve_steady_ns with Newton), `ufe.dfg.steady.run_steady`.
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
