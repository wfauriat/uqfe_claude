# Task T12-docs: README, DESIGN.md (numerical choices), VERIFICATION.md

Context: G0–G3 are done and committed; G4 (periodic study, worker T11; onset map, worker T10) is still
running concurrently, so do NOT run heavy computations (at most 1 process, short commands only) and do NOT
touch their files (`scripts/study_unsteady.py`, `scripts/onset.py`, `docs/STUDY_UNSTEADY.md`,
`docs/ONSET.md`, `docs/results/unsteady|onset`, `docs/figures/unsteady|onset`, `src/ufe/ns/stability.py`).
Read the code, docstrings, existing docs (`docs/DESIGN.md` skeleton with frozen contracts,
`docs/BUILD_LOG.md`, `docs/STUDY_STEADY.md`, `docs/verification/*.md`, `docs/plans/WP5-workbench-gui.md`
(draft only, mention as future work)), and `SPEC_HIGH_LEVEL.md` §7–8.

Own these files: `README.md`, `docs/DESIGN.md` (extend; keep the frozen-contract sections intact),
`docs/VERIFICATION.md`. Do not edit code.

Required
- `README.md`: what the repo is (two packages + adapter), setup with uv (Python 3.13, `uv sync`), quickstart
  (run the fast tests; DFG 2D-1 single run in 5 lines via `ufe.dfg.steady.run_steady`; 2D-2 via
  `run_unsteady`; a tiny uqkit example on Ishigami: design → GP → Sobol; using `ufe_uq.CylinderModel` with
  `uqkit.study.Study`), the scripts list with what each produces and approximate cost, repository layout,
  docs index (DESIGN, VERIFICATION, STUDY_STEADY, STUDY_UNSTEADY, ONSET, BUILD_LOG), ground rules
  (owned numerics, allowed libraries), and a note on threads (`OMP_NUM_THREADS=1` etc. for campaigns).
  Verify every code snippet actually runs (run them, short only).
- `docs/DESIGN.md`: architecture diagram (text), data contract between packages (Model/ModelResult/Status,
  fields + FE-mass weights on reference geometry, parameter mapping, run hash), and the numerical choices
  WITH reasons (SPEC §7 questions 1–3 and 9 at least): Taylor–Hood P2/P1 isoparametric; mesh generator
  (O-grid + size-field Delaunay) and levels (sizes, dofs, costs); geometry variation by topology-preserving
  morphing (validity box); steady Picard→Newton; BDF2 semi-implicit with extrapolated convection and the
  time-step rule (dt = 1/200 at U_max = 1.5, scaled) and why (accuracy, not stability); GMRES with reused LU;
  volume-form forces (vs boundary integral, measured difference); phase-independent outputs (time-mean,
  RMS, first harmonic) and why; uqkit design (array-level APIs, canonical unit cube, Study resumability,
  weighted POD with mass matrix, GP universal kriging + closed-form LOO, PCE, calibration with surrogate +
  discretisation variance). Leave clearly marked placeholders "(see STUDY_UNSTEADY.md / ONSET.md)" for
  G4 numbers (questions 4–8) rather than inventing them.
- `docs/VERIFICATION.md`: consolidated convergence tables (from docs/verification/fem_convergence.md and
  the T06/T07 results: Poisson, Stokes, curved boundary, Kovasznay, Taylor–Green temporal order), DFG 2D-1
  and 2D-2 tables per level with reference intervals (from docs/verification/dfg_2d1.md, dfg_2d2.md,
  dfg_2d2_runs/*.json), campaign-level deviation from the finest level for each quantity (SPEC §5:
  "report the deviation"), costs and throughput (docs/verification/cost.md), the UQ known-answer tests list
  with where they are tested, and the test-suite runtime (run `uv run pytest -q` ONCE with
  OMP_NUM_THREADS=1 and report the time; note the machine is loaded). Cite sources for reference values
  (Schäfer & Turek 1996; Nabh 1998; FEATFLOW pages; Kovasznay 1948; Taylor–Green).
Keep it factual: every number must come from a file in the repo or a command you ran.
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
