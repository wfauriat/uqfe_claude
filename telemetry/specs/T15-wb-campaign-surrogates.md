# Task T15-wb-campaign-surrogates: services + tabs for Campaign (DOE) and Surrogates (incl. sensitivity)

Own: `src/uqfe_workbench/services/{campaign,surrogates}.py`, `services/plotting/{doe,surrogates}.py`,
`ui/tabs/{campaign,surrogates}.py`, `tests/workbench/test_services_campaign_surrogates.py`,
`tests/workbench/test_ui_campaign_surrogates.py`. Workers T13 (services core: runners, project) and
T14 (Qt shell, jobs bridge, widgets MplCanvas/ParamForm/RunTable/OpsLog) work IN PARALLEL.
Order of work: (1) services + plotting + their tests first (pure Python, no Qt, uses uqkit/ufe_uq directly);
(2) then the two tabs, reusing T14's widgets and `ui.jobs` and registering the tabs through T14's tab
registry in `ui/app.py` (read it; if not there yet, build the tabs as standalone QWidgets with a constructor
`(project, runner_bridge, parent=None)` and test them standalone; do not edit app.py — report).
Campaign runs go through `services.runners.RunnerPool.submit_campaign` (T13).

Implement (plan §4.3–4.4):
- `services/campaign.py`: parameter-space editing model (list of rows: name, distribution + params, role,
  unit) <-> `uqkit.space.ParameterSpace` (to/from dict, JSON file); validation against the geometry box
  (ufe.mesh.dfg.check_geometry on box corners) and onset map (warn if the Re range straddles Re_c from
  `docs/results/onset/onset.json` when present); design generation (MC, LHS + maximin restarts, Sobol,
  Saltelli, Morris) with seed; cost estimate from measured per-run costs (`docs/verification/cost.md` values as
  defaults per level/mode, or a pilot timing), returning n_runs × cost / runners; dataset browsing: open a Study
  directory or Dataset file (incl. existing `runs/study_steady/...` read-only), filter by status, columns.
- `services/surrogates.py`: fit/validate/predict wrappers: scalar GP (kernel, ARD, mean, noise, restarts),
  PCE (degree/auto, q, LS/OMP), baselines; field surrogate = weighted POD (field_weights from ufe_uq) + GP
  per mode, energy/n_modes; validation (k-fold CV or test dataset): Q², RMSE, 68/95 % coverage, standardised
  residuals, learning curve, field Q² in the FE-mass norm, per-sample field error; interactive prediction at a
  point (scalars with intervals; field mean + std map ready for plotting via services.results-style
  triangulation — reuse `services.results` from T13 when available); sensitivity: Sobol first/total with CIs on
  a surrogate, Morris from a Morris dataset, per-node Sobol map of a field.
- plotting: design pair plot (scatter matrix), status histogram, parity plots with error bars, residual
  histogram vs N(0,1), learning curves, POD energy, mode maps, Sobol bars with CIs, Morris μ*–σ plot, Sobol maps.
- tabs: Campaign (space editor table, design generator panel + pair-plot preview + cost estimate, run panel
  with runner count spin box (per-campaign override), Start/Pause(=cancel, resumable)/Resume/Cancel, live
  RunTable + progress/ETA + status histogram, dataset browser with input-vs-output scatter and "send row to
  Case/Results"); Surrogates (data/outputs selection, model settings, background fit via `ui.jobs.run_in_thread`,
  hyperparameter table, validation views, interactive slider predictor with field map + std toggle +
  "compare with solver" button submitting a single run, sensitivity sub-panel; save surrogate into Project).
Acceptance: services tests (no Qt) — space round trip, each design type, cost estimate, GP + POD field
surrogate fit/validate on a small synthetic or stored dataset (e.g. build 12 level-0 steady runs ONCE in a
session-scoped fixture with 2 workers, or synthetic fields on the level-0 mesh), Sobol on a surrogate of
Ishigami; UI tests (offscreen) — both tabs build, generate a design and show the pair plot, fit a GP on a tiny
dataset in the background and display Q²/parity, run a 2-run campaign through the real RunnerPool when
available (else a fake).
WP5 context (read first): `docs/plans/WP5-workbench-gui.md` is the work-package spec (user-confirmed
decisions in §2/§8: PySide6, optimisation tab deferred, adjustable runners, thin services adapter, read-only
ops log, no console). Skeleton and FROZEN interface stubs already exist and are committed:
`src/uqfe_workbench/services/runners.py` (RunnerPool, JobInfo, WorkerInfo, Event),
`services/project.py` (Project, Settings), `ui/jobs.py` and `ui/widgets/mpl_canvas.py` (documented APIs),
`__main__.py` (entry point calling `uqfe_workbench.ui.app.run_app(argv)`). Keep those public signatures;
if a signature must change, keep backwards compatibility and state it in your report.
Layering (enforced by `tests/test_independence.py`, keep it green): `services/` is pure Python (NO Qt
imports, incl. matplotlib Qt backends) and is the ONLY workbench code importing ufe / uqkit / ufe_uq;
`ui/` imports PySide6 + services only (never ufe/uqkit/ufe_uq). ufe/uqkit/ufe_uq never import the workbench
or Qt. Back-end additions to ufe/uqkit are allowed ONLY where your task says so, as plain-Python, GUI-agnostic,
tested features.
Environment: PySide6 + pytest-qt are installed (`uv sync --extra gui` done). UI tests: put
`pytestmark = pytest.mark.gui` and `pytest.importorskip("PySide6")` at the top, run with
`QT_QPA_PLATFORM=offscreen uv run pytest tests/workbench/<yours>`. Services tests must pass without
PySide6 (do not import Qt in them). Plotting functions in `services/plotting/` use matplotlib with
`Figure()` objects (no pyplot global state), so they work under Agg and inside Qt canvases.
Use tiny inputs in tests: level-0 steady runs (~2.5 s), tiny synthetic datasets, no unsteady runs longer than
a few seconds (use t_end caps). Keep each worker's test files < 30 s total.
Machine is shared with a running heavy study (worker T11): use at most 2 processes for your own
computations, export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1, no campaigns larger than ~4 level-0 runs.
Other WP5 workers run in parallel: only edit the files your task owns.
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
