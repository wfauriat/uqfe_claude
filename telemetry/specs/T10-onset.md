# Task T10-onset: shedding onset across the parameter box (linear stability + unsteady confirmation)

Goal (SPEC §6 hazard 2, §7 Q4, stretch S-i): determine where the Hopf bifurcation (onset of vortex shedding)
lies as a function of geometry and inflow, so the periodic-regime study (worker T11, running concurrently) can
choose a box that does not straddle it. T11 will read `docs/results/onset/onset.json` when it exists.

Own these files: `src/ufe/ns/stability.py` (new module), `scripts/onset.py`, `tests/ufe/test_stability.py`,
`docs/results/onset/` (small JSON/CSV), `docs/figures/onset/`, `docs/ONSET.md` (short report). CPU budget:
at most 4 processes at a time.

Required
1. `stability.py`: linear stability of a steady Navier–Stokes solution: generalized eigenproblem
   J q = λ M q with J the Newton Jacobian (Oseen + Newton terms, Dirichlet rows removed or eliminated)
   and M the velocity mass matrix (zero pressure block); leading eigenvalues (largest real part) by ARPACK
   shift-invert (`scipy.sparse.linalg.eigs` with sigma, a few shifts along the imaginary axis near the
   expected Strouhal frequency ω ≈ 2π·St·Ū/D, St ~ 0.2–0.3), returning eigenvalues and modes. Critical
   Reynolds number Re_c by secant/bisection on Re ↦ max Re(λ) (at fixed geometry/asymmetry), and the
   critical frequency (St_c = Im(λ) D / (2π Ū)). Tests (fast): eigen-solver on a small problem with a
   known answer (e.g. Stokes/Poiseuille channel decays: all Re(λ) < 0; a hand-made generalized problem);
   leading eigenvalue for the DFG reference geometry is stable at Re = 20 and unstable at Re = 100 on level 0.
2. Validate against unsteady runs on level 0: for the reference geometry, run_unsteady at a few Re around
   the predicted Re_c (with a small `perturb`), measure growth/decay of C_L amplitude and compare the onset;
   compare Re_c on levels 0 and 1 (discretisation sensitivity). Literature context: Re_c ≈ 47 for an
   unconfined circular cylinder (Re on D and free-stream speed); confinement (blockage D/H ≈ 0.24) and the
   off-centre position shift it — report your value with Re on the mean inflow (DFG convention), cite sources.
3. Map Re_c over the geometry/inflow box the studies use: radius ∈ [0.04, 0.06], yc ∈ [0.18, 0.22],
   inflow_asym ∈ [−0.2, 0.2], aspect ∈ [0.7, 1.4] (fixed area), angle ∈ [−π/8, π/8]: a coarse design (e.g.
   corners + LHS ~ 30 points, level 0), plus 1-D cuts. Note the natural length for Re in that case: report
   Re_c both with D_ref = 0.1 (the convention of DFGConfig.Re) and with the actual obstacle cross-stream extent.
   Write `docs/results/onset/onset.json` EARLY with the reference-geometry Re_c and a provisional range, then
   update it with the full map: {"Re_c_reference": ..., "Re_c_min_over_box": ..., "Re_c_max_over_box": ...,
   "recommended_min_Re_for_periodic_study": ..., "samples": [...]}.
4. `docs/ONSET.md`: method, validation vs unsteady runs, map figures, recommendation for the periodic study
   (minimum Re with a safety margin) and for the steady study (maximum Re). Also report the cost of one
   stability computation (it should be much cheaper than an unsteady run).
Keep fast tests < 15 s.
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
