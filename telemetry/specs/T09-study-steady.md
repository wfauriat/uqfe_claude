# Task T09-study-steady: end-to-end UQ study in the steady regime (G3) + docs/STUDY_STEADY.md

Context: everything needed exists and is tested: `ufe_uq.CylinderModel` (read `src/ufe_uq/model.py`:
parameter names, fields, `field_weights`, `node_coordinates`), `uqkit` (space, doe, study, data, reduction,
surrogates gp/pce/field/linear/validation, sensitivity, calibration incl. likelihood with surrogate variance,
laplace, mcmc, smc, diagnostics, coverage). Costs: level-0 steady run ≈ 2.5 s, level 1 ≈ 7 s, level 2 ≈ 45 s
(docs/verification/cost.md; throughput saturates around 8 workers — use 8). DFG 2D-1 verification in
docs/verification/dfg_2d1.md. Do NOT modify ufe, uqkit or ufe_uq sources: if you find a bug or a missing
feature, work around it in your script and describe it precisely in your report (the coordinator will
dispatch a fix). Another worker may be running heavy unsteady computations: never use more than 8 processes.

Own these files: `scripts/study_steady.py` (single entry point, stages cached on disk and resumable via
uqkit Study directories under `runs/study_steady/` which is git-ignored), `docs/STUDY_STEADY.md`, figures in
`docs/figures/steady/`, small result tables/JSON in `docs/results/steady/` (keep committed artefacts small:
< 5 MB total; no raw run files), and a fast smoke test `tests/integration/test_study_steady_smoke.py`
(runs the pipeline functions on a tiny design or synthetic data in < 15 s).

Study design (justify choices in the report; you may refine boxes after a pilot)
- Parameters (≥ 3 incl. geometry, all in the steady regime Re ≲ 40 — check no sample sheds: verify by the
  steady solver converging and, for a handful of highest-Re samples, by a short unsteady check only if
  `ufe.dfg.unsteady.run_unsteady` exists): U_max and nu (both LogUniform, equal log-width so that Re varies
  ~10–40), inflow_asym U(−0.2, 0.2), radius U(0.04, 0.06), yc U(0.18, 0.22). Level 0 = campaign level.
- Outputs: scalars C_D, C_L, dp, L_a; fields u_x, u_y, p, vorticity (FE-mass weighted).
- Designs: LHS/Sobol training sets with learning curves (e.g. n = 16, 32, 64, 128, 256) chosen from measured
  cost; an independent test set (e.g. 128 runs) for honest validation in addition to CV.
- Surrogates: GP (Matérn 5/2 ARD) and PCE (LOO-selected degree) for each scalar, vs baselines
  (LinearRegression with quadratic features, MeanPredictor); field surrogate = weighted POD + GP per mode,
  Q² in the FE-mass norm, energy captured vs modes, coverage of predictive intervals (68/95 %) on the test set.
  Learning curves (Q² vs n) for scalars and fields; identify any output that cannot be learned and explain it.
- Sensitivity: Sobol first/total with bootstrap CIs computed on the best surrogate (large Saltelli design) AND,
  for at least one output, directly on the solver with a modest Saltelli design as a check; Morris screening
  on the solver; per-node Sobol maps of a field output (e.g. speed or u_x) via the field surrogate, plotted on
  the mesh. Dimensional-analysis check (SPEC §5): dimensionless outputs (C_D, C_L, L_a/D) depend on U_max and
  nu only through Re — verify (a) directly on the solver: pairs with same Re, different (U_max, nu) give equal
  C_D to solver tolerance; (b) Sobol indices of U_max and nu are equal within CIs (equal log-widths), and the
  dimensional dp behaves differently (explain why: Δp scales with U²).
- Calibration (no inverse crime): synthetic observations generated on level 2 (or 1 if cost forces it,
  justify) at a "true" θ, plus Gaussian noise; observables e.g. C_D, dp, L_a (+ a few point velocities if
  useful); calibrate ≥ 2 parameters with priors from the study box; discuss identifiability (C_D alone only
  constrains Re; dp breaks the U/nu degeneracy). Likelihood includes surrogate predictive variance AND a
  level-0-vs-fine discretisation bias term (estimated from a few paired level-0/level-2 runs). Engines: Laplace +
  adaptive Metropolis (or SMC); R̂/ESS diagnostics; posterior plots. Coverage over repeated synthetic truths
  (e.g. 20–30 truths, level 1 or 2 runs) for 50/80/95 % intervals, compared to nominal; also show what
  happens without the discretisation-bias term.
- Report `docs/STUDY_STEADY.md`: setup, parameter box and why, costs, designs and sample sizes (justified by
  learning curves), CV + test scores tables for every scalar and field, figures (parity plots, learning
  curves, POD energy, mode shapes, Sobol bars, Sobol maps, posteriors, coverage), dimensional-analysis
  check, failed-run accounting, conclusions and limitations.
Wall-time budget: the whole script should finish in well under an hour on 8 workers.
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
