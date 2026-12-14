# Task T16-wb-calibration: services + tab for Calibration (posteriors, traces, diagnostics, coverage)

Own: `src/uqfe_workbench/services/calibration.py`, `services/plotting/calibration.py`,
`ui/tabs/calibration.py`, `tests/workbench/test_services_calibration.py`,
`tests/workbench/test_ui_calibration.py`. Workers T13 (services core), T14 (Qt shell/widgets), T15
(campaign/surrogates services: fitted surrogates are stored in the Project by T15's tab) work IN PARALLEL.
Order of work: (1) services + plotting + tests first (pure Python, no Qt); (2) then the tab, reusing T14's
widgets (`MplCanvas`, `ui.jobs.run_in_thread`) and registering through T14's tab registry in `ui/app.py`
(read it; if absent, build a standalone QWidget `(project, runner_bridge, parent=None)` and test it standalone;
do not edit app.py — report). For surrogates, accept any object with `predict(X, return_std=True)` (uqkit
API) so you do not depend on T15's internals; the Project stores them under `project.surrogates[name]`.

Implement (plan §4.5):
- `services/calibration.py`: observation sets (manual entry / CSV / synthetic: true θ + chosen finer mesh
  level run through `services.runners`/`ufe_uq` + Gaussian noise; record level and seed — enforce "finer level
  than the surrogate training level" with a warning otherwise); model assembly: choose observables ↔
  surrogates, calibrated parameters + priors from the ParameterSpace roles (others fixed at chosen values),
  options include surrogate predictive variance and a discretisation-bias term (mean/variance either user-given
  or estimated from paired runs in a dataset); engines: Laplace, adaptive Metropolis, ensemble sampler, SMC
  (uqkit.calibration) with settings and a progress callback / cancel flag where the engines allow (if they do
  not, run in chunks or report progress coarsely; do not modify uqkit unless trivially and with a test);
  diagnostics (split-R̂, ESS, acceptance, MCSE summary table, flag R̂ > 1.01); posterior predictive for each
  observable and a posterior-predictive field map (mean/std) through a field surrogate when one is selected;
  coverage experiment over a list of synthetic truths (uqkit.calibration.coverage).
- `plotting/calibration.py`: trace plots (burn-in shaded), corner plot (1-D marginals + 2-D hexbin/KDE,
  prior overlay, truth marker, Laplace ellipses overlay), R̂/ESS bar plot, posterior-predictive vs observed,
  coverage plot (empirical vs nominal with binomial CIs).
- `ui/tabs/calibration.py`: observation editor/loader/synthetic generator, model panel, engine panel with
  settings + Run/Cancel (background), views: traces, corner, diagnostics table, predictive, field map,
  coverage; save the calibration into the Project.
Acceptance: services tests (no Qt) — on a conjugate linear-Gaussian toy (surrogate = exact linear model with
`predict(X, return_std=True)` returning zero std): every engine recovers the analytic posterior (reuse the
tolerances of tests/uqkit/test_calibration.py), diagnostics computed, plots render (Agg), coverage helper works;
UI tests (offscreen) — tab builds, runs Laplace + short adaptive Metropolis on the toy in the background,
shows traces/corner/diagnostics.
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
