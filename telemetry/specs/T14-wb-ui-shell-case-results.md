# Task T14-wb-ui-shell-case-results: Qt shell, jobs bridge, common widgets, Case and Results tabs

Own: `src/uqfe_workbench/ui/{app,jobs,theme}.py`, `ui/widgets/{mpl_canvas,param_form,ops_log,run_table}.py`,
`ui/tabs/{case,results}.py`, `tests/workbench/test_ui_shell.py`, `tests/workbench/test_ui_case_results.py`.
Worker T13 implements the services you call (`services.runners`, `services.project`, `services.case`,
`services.results`, `services.logbus`, `services/plotting/{fields,forces}`) IN PARALLEL: code against the
frozen stubs and the APIs listed in the plan; until T13's implementation lands, test your widgets with
small fakes (e.g. a FakeRunnerPool in your tests implementing the stub API). Re-run your tests against the
real services at the end (check `services/runners.py` no longer raises NotImplementedError) and fix
integration issues on your side; report any API mismatch precisely.
Other workers (T15 Campaign/Surrogates tabs, T16 Calibration tab) will reuse your widgets
(`MplCanvas`, `ParamForm`, `RunTable`, `OpsLog`) and add their tabs to the main window: make tab
registration simple (e.g. `MainWindow.add_tab(widget, title)` plus a registry in `app.py` that imports
`ui.tabs.campaign`, `ui.tabs.surrogates`, `ui.tabs.calibration` if those modules exist).

Implement (plan §2–§4.2, §5, §6):
- `app.py`: `run_app(argv)`, `MainWindow` (QMainWindow): tabs Case, Results (+ registry for others),
  menus (New/Open/Save project, Export script, Preferences, About with versions + citations), status bar
  (jobs running, runners in use / cap, project path), dockable read-only Ops log, Preferences dialog with
  runner cap (spin box, warning above physical cores, applies via RunnerPool.set_n_runners), thread-pool
  cap, default level, light/dark palette (`theme.py`).
- `jobs.py`: `run_in_thread(fn, *args, on_result, on_error, on_progress)` on a QThreadPool (cap from
  settings); `RunnerBridge(QObject)` polling `RunnerPool.poll()` every ~200 ms and emitting
  job_status/job_progress/log_record/job_result/job_error signals.
- widgets: `MplCanvas` (per stub: canvas + toolbar, `draw_with(fn)`, `save`), `ParamForm` generated from
  `services.case` parameter table (spin boxes/sliders, units, tooltips, validation messages inline,
  derived Re/Ū labels, regime badge), `OpsLog` (dock content: read-only jobs/workers table — job id, kind,
  status, progress bar, elapsed/ETA, worker pid, current hash, CPU %, RSS — and read-only log view with level
  filter, search, save-to-file; NO command input), `RunTable` (read-only table of runs with status colours).
- `tabs/case.py`: ParamForm + mode/level + solver options panel + live geometry/inflow/mesh preview
  (debounced redraw) + presets + Run/Cancel + progress bar + live C_L(t) mini-plot for unsteady runs; on result,
  store the RunRecord in the Project and switch to Results.
- `tabs/results.py`: field selector, contour map (cmap, symmetric/auto limits, isolines, zoom presets,
  mesh overlay, streamlines), forces/history plots + spectrum for unsteady, QoI table with DFG pass/fail
  colouring, line-profile tool (two points entered or clicked), exports (PNG/SVG, CSV of QoIs/histories,
  npz of fields).
Acceptance (pytest-qt, offscreen): window builds with all available tabs; Preferences change runner cap
and calls set_n_runners; Ops log is read-only (no editable cells, no input line) and shows a fake job;
event loop stays responsive while a (fake or real) job runs (QTimer tick counter advances); Case tab runs a
real level-0 steady case end-to-end through the real RunnerPool (once available) and Results shows a contour
plot and QoI table; Cancel works. `uv run python -m uqfe_workbench` starts (check with a timer that closes
the window under offscreen).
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
