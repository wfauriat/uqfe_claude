# Task T17-wb-polish-docs: workbench integration polish, screenshots, docs/WORKBENCH.md

Context: the workbench (WP5) is implemented and committed (T13 services core, T14 shell/Case/Results,
T15 Campaign/Surrogates, T16 Calibration). Read `docs/plans/WP5-workbench-gui.md` and the code under
`src/uqfe_workbench/`. Known integration issues reported by those workers:
1. `project.surrogates[name]` storage format: T16's calibration accepts the object itself, or a dict/record
   holding it under `model`/`surrogate`/`fitted`; make T15's Surrogates tab store one documented record format
   (e.g. dict with `model`, `kind`, `inputs`, `outputs`, `level`, `script`, `coords` for field surrogates) and
   make Calibration read exactly that; add a test that a surrogate fitted in the Surrogates tab is selectable
   and usable in the Calibration tab.
2. `Project.subscribe/notify` are now implemented by T13; remove the try/except NotImplementedError
   workarounds in tabs, make tabs refresh on the relevant topics (e.g. Calibration's surrogate list on
   "surrogate", Surrogates' dataset list on "dataset", Results on "run").
3. Duplicate P2→refined-P1 triangulation: `services/surrogates.field_triangulation` duplicates
   `services/results.refined_triangulation`; make the former delegate to the latter (keep the public name).
4. The UI calls a private helper `services.surrogates._bounds`: expose a public function and use it.
5. `export_script` for surrogate/calibration records uses `record["script"]` when present: make T15/T16
   record builders put a runnable script there (fit/calibration reproduced headlessly from the dataset path and
   settings); test that the exported scripts compile and that one tiny one runs.
6. Workbench test runtime: the four test files together take ~2 min wall under load. Reduce: share a
   session-scoped fixture for the real level-0 steady run(s) and a single RunnerPool where possible, shrink
   sizes; target < 60 s for all of `tests/workbench` on an unloaded machine (measure with
   OMP_NUM_THREADS=1). Keep coverage of each acceptance item in the plan §6.
Docs: `scripts/workbench_screenshots.py` (offscreen, QT_QPA_PLATFORM=offscreen): build the main window,
populate each tab with tiny real data (level-0 steady run, tiny design, GP on a small synthetic or stored
dataset, Laplace + short MCMC on a toy), grab each tab (`QWidget.grab().save`) into
`docs/figures/workbench/*.png`; `docs/WORKBENCH.md`: install (`uv sync --extra gui`), launch
(`uv run uqfe-workbench`), layering (services vs ui, no GUI deps in core packages), each tab with its
screenshot and a short how-to, runner settings and resource advice (runner cap, single BLAS thread, memory
guard), the read-only operations log, project save/load and script export, known limitations, deferred
optimisation tab. Add a link to it in README.md (append a short "Workbench" section only; do not rewrite
other README parts).
Own: `src/uqfe_workbench/**` (all workbench code now), `tests/workbench/**`, `scripts/workbench_screenshots.py`,
`docs/WORKBENCH.md`, `docs/figures/workbench/`, README.md (append-only section). Do not touch ufe/uqkit/
ufe_uq sources (report if needed), nor `scripts/study_unsteady.py`, `scripts/onset.py`, `docs/STUDY_UNSTEADY.md`,
`docs/ONSET.md`, `docs/results/**`, `docs/figures/{unsteady,onset}` (workers T10/T11 are finishing).
Machine is shared with a heavy study: at most 2 processes for your computations; OMP_NUM_THREADS=1.
Keep layering tests (`tests/test_independence.py`) green and ruff clean.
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
