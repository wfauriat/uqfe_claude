# WP5 — `uqfe_workbench`: desktop GUI over ufe + uqkit (DRAFT, not launched)

Status: draft spec, written by the coordinator during G4 at the user's request. It is not yet
dispatched. SPEC_HIGH_LEVEL §9 lists GUIs as out of scope; this is a user-requested addition
beyond the brief and will be logged as such (`tlog.py note`) when launched.

## 1. Goal

A desktop workbench that drives the existing packages interactively without re-implementing any
numerics:

- **Single case:** set up and run one case, then inspect fields, forces and QoIs.
- **Campaign:** design and run a DOE campaign with live progress and resumability.
- **Surrogates:** fit and validate surrogates (GP, PCE, POD field surrogates).
- **Calibration:** calibrate against observations, with posterior and trace views.
- **Optimisation (optional):** optimise the design on the GP predictors of QoIs and fields.

## 2. Ground rules

- **Decisions confirmed by the user:**
  - Qt binding: PySide6.
  - The optimisation tab is deferred.
  - The number of runners (worker processes) is user-adjustable.
  - A thin adapter (service layer) sits between the GUI and the solver/UQ packages.
  - No IPython kernel or console in the GUI; a read-only log of running operations and workers instead.
- **Strict layering (no GUI leakage into existing packages):**

  ```
  ufe, uqkit, ufe_uq          (unchanged layering; never import Qt nor uqfe_workbench)
        ▲
  uqfe_workbench.services     thin adapter: pure Python, NO Qt import; the ONLY workbench
                              modules allowed to import ufe / uqkit / ufe_uq
        ▲
  uqfe_workbench.ui           Qt (PySide6) widgets, tabs, plotting canvases; imports services
                              only (never ufe / uqkit / ufe_uq directly)
  ```

  - `services` exposes plain data (dataclasses, numpy arrays, dicts) and plain-Python callbacks or cancellation tokens. No Qt types cross the boundary.
  - The `ui` layer wraps services calls in Qt jobs and signals.
  - Enforced by tests:
    - `ufe`, `uqkit` and `ufe_uq` never import `PySide6`, `matplotlib.backends.backend_qt*` or `uqfe_workbench`;
    - `uqfe_workbench.services` never imports `PySide6`;
    - `uqfe_workbench.ui` never imports `ufe`, `uqkit` or `ufe_uq`.
    - Extend `tests/test_independence.py` accordingly.
- **Installable without GUI dependencies:**
  - PySide6 goes only in an optional extra, `[project.optional-dependencies] gui = ["PySide6>=6.7"]`, with `pytest-qt` in the dev group.
  - `pip install uqfe` (or `uv sync` without the extra) must keep working, and the existing test suite passes without PySide6 installed. GUI tests `pytest.importorskip("PySide6")` and are marked `gui`.
  - The `uqfe-workbench` entry point prints a clear message if the extra is missing.
  - `pyproject.toml` changes are made by the coordinator before launch.
- **No numerics in the GUI:**
  - Every computation goes through `services`, which calls the public APIs: `ufe_uq.CylinderModel`, `ufe.dfg.*`, `uqkit.*`.
  - Missing back-end features are added in the back-end package (plain Python, tested, no GUI concepts), for example an optional `progress: Callable[[dict], None] | None` callback in `run_unsteady`.
- **Plotting:**
  - matplotlib, with pure plotting functions in `services/plotting/`: arrays in, Figure out, Agg-safe and testable headless.
  - The `ui` layer embeds the figures via `FigureCanvasQTAgg` plus `NavigationToolbar2QT`.
  - No other GUI or plotting frameworks.
- **Responsiveness and runners:**
  - The UI thread never runs a solver, a fit or a sampler.
  - Short jobs (fits, predictions, Laplace, a single level-0 steady run) go to a `QThreadPool` job runner that sends `progress/result/error` signals.
  - Solver runs and campaigns go to a process pool via `services.runners`, reusing `uqkit.study.Study` semantics: 1 BLAS/OpenMP thread per worker, resumable, with cancellation.
  - **The number of runners is user-adjustable:**
    - a global setting in Preferences, defaulting to `min(8, physical_cores // 2)`;
    - a per-campaign spin box with a "max = logical cores" guard and a warning above the physical core count;
    - a separate cap for the in-process thread pool.
    - Changing the count while a campaign runs takes effect at the next scheduling point: the pool is drained and re-created; completed runs are never lost (Study resumability).
    - A memory guard estimates RSS per worker from a pilot run and warns if `workers × RSS` exceeds 70 % of available RAM.
  - Unsteady runs report progress (t, C_L) through the plain-Python `progress` callback added to `run_unsteady`. In worker processes the callback posts to a `multiprocessing` queue, which `services.runners` drains.
- **Read-only operations log (replaces any console):**
  - A dock with two read-only views:
    1. **Jobs and workers table:** job id, kind (single run, campaign, fit, calibration), status, progress, elapsed time and ETA, the runner/worker PID, the current run's config hash, and per-worker CPU and RSS (sampled with `os` / `/proc`, no extra dependency).
    2. **Log stream:** Python `logging` records from services plus worker-side log lines forwarded through the queue, with level filter, search and "save log to file".
  - No command input and no code execution from the GUI.
- **Session state:**
  - A single `Project` object (pure Python, no Qt) holds the current case config, the last single-run results, the parameter space, the designs and Study directories, the fitted surrogates, the observations and posteriors, and the optimisation results.
  - It saves to and loads from a project directory (JSON plus npz, pickled surrogates with a version tag).
  - Tabs read and write the `Project` and react to its change signals through a small Qt adapter.
  - This keeps the logic testable without a display.
- **Failures are data:** non-OK runs are shown with their status (colour-coded) and never plotted as values. Every job error appears in a log panel with its traceback.
- **Reproducibility:**
  - Every run shows its `DFGConfig` hash.
  - Every design or fit records its seed.
  - "Export script" writes a plain Python script that reproduces the current campaign, surrogate or calibration headlessly.

## 3. Shell (main window)

- A `QMainWindow` with tabs in this order (Optimisation deferred to phase 2):
  1. Case
  2. Results
  3. Campaign
  4. Surrogates
  5. Calibration
- A status bar showing running jobs, runners in use against the cap, and the project path.
- The dockable read-only operations log (§2).
- Menu: New, Open or Save project; Export script; Preferences (runner cap, thread-pool cap, default mesh level, theme); About (versions, citations).
- Entry point `uqfe-workbench` (console script), also runnable with `python -m uqfe_workbench`.

## 4. Tabs

### 4.1 Case (single run)

- **Parameter form** generated from a declarative table of the adapter's parameter names and ranges (`U_max` or `Re`, `nu`, `inflow_asym`, `xc`, `yc`, `radius`, `aspect`, `angle`, `dt`, `t_end`) plus `mode` (steady or unsteady) and mesh `level`.
- **Live derived quantities:** Re and Ū.
- **Regime hint** from `docs/results/onset/onset.json`: steady, near onset or shedding.
- **Validity** from `check_geometry`, with invalid input disabling Run.
- **Live preview canvas:**
  - the channel with the obstacle, redrawn as the parameters change;
  - the inflow profile u(y) for the current `U_max` and `inflow_asym`;
  - a mesh overlay toggle showing the morphed mesh of the chosen level (cheap: the morph takes about 50 ms).
- **Solver options:** an expandable panel for `config.extra` (tolerances, K, `t_max`, solver).
- **Run and Cancel** buttons, a progress bar and, in unsteady mode, a live C_L(t) mini-plot. The result is stored in the `Project` and the view switches to the Results tab.
- **Presets:** DFG 2D-1, DFG 2D-2, and "load from a campaign row".

### 4.2 Results (single run visualiser)

- **Field map:** filled contour plot (`tricontourf`) of a chosen field, with an optional isoline overlay:
  - speed, u_x, u_y, pressure, vorticity;
  - unsteady: mean, RMS and first-harmonic fields.
- **Plotting on P2 data:** P2 nodal data is drawn on a refined P1 sub-triangulation (each P2 triangle split into 4 using the edge-midpoint nodes, curved nodes included). Vorticity comes from `ufe_uq.fields.vorticity`.
- **Plot controls:**
  - colour map and symmetric or auto limits;
  - zoom presets (full channel, near-obstacle box);
  - optional streamlines or velocity arrows (interpolated on a regular grid with `ufe.fem.evaluate`, masked inside the obstacle);
  - optional mesh overlay.
- **Forces:**
  - steady: C_D and C_L values;
  - unsteady: C_D(t), C_L(t) and Δp(t) histories with the measured window shaded, the C_L spectrum or period, and St.
- **QoI table:** every scalar, with DFG reference intervals and a pass/fail colour when the case is a DFG preset.
- **Profiles along a user-drawn line,** for example u_x on the wake axis, giving the recirculation length L_a.
- **Exports:** PNG/SVG figures, CSV of QoIs and histories, and npz of fields.

### 4.3 Campaign (DOE)

- **Parameter-space editor:**
  - table of parameters with distribution (Uniform, Normal, LogUniform, …) and its parameters, role (uncertain, design, calibrated, fixed) and unit;
  - validated live against the geometry validity box and the onset map, with a warning when the box straddles the onset;
  - save and load as JSON via `ParameterSpace.to_dict`.
- **Design generator:** MC, LHS (maximin restarts), Sobol, Saltelli (for Sobol indices) and Morris, with n and seed. Show the n × cost estimate from measured per-run costs (`docs/verification/cost.md`, or a 3-run pilot button).
- **Design preview:** scatter-matrix (pair plot) of the design in physical units, with the unit-cube option.
- **Run panel:**
  - Study directory and worker cap; Start, Pause and Resume (via Study resumability), and Cancel;
  - live table of runs (status, wall time, hash);
  - progress and ETA; status histogram.
- **Dataset browser:**
  - load an existing Study or Dataset (including the `runs/study_steady` and `runs/study_unsteady` outputs);
  - filter by status;
  - scatter of any input against any scalar;
  - send a row to Case/Results to view its fields.

### 4.4 Surrogates

- **Data:** choose a Dataset; select scalar outputs and/or field outputs; choose the train/test split (k-fold CV, or a separate test Dataset).
- **Scalar surrogates:**
  - GP: kernel (Matérn 5/2 or RBF), ARD, mean (constant, linear or zero), noise or nugget, number of restarts;
  - PCE: degree or auto, q-norm, LS or OMP;
  - baselines: linear or quadratic, and mean.
  - Fit runs in the background.
  - Table of fitted hyperparameters (length-scales per input) and the PCE degree or number of terms.
- **Field surrogate:**
  - weighted POD with `field_weights` (FE mass);
  - energy plot (cumulative, with a chosen n_modes or energy threshold);
  - mode shapes as contour maps;
  - coefficient regressor choice.
- **Validation views:**
  - Q², RMSE and 68/95 % coverage table per output, for CV and test;
  - parity plots with error bars;
  - standardised-residual histogram against N(0, 1);
  - learning curve (runs a refit over n subsets in the background);
  - field Q² in the FE-mass norm;
  - per-sample field error map.
- **Interactive predictor:**
  - one slider per input;
  - live prediction of scalars, with intervals, and of the field map (mean, plus the predictive-std map toggle);
  - side-by-side "compare with solver" button running the true case at the slider point.
- **Sensitivity sub-panel:**
  - Sobol first and total indices with CIs, computed on the surrogate (choose n);
  - Morris (μ*, σ) plot from a Morris Dataset;
  - per-node Sobol map of a field output.
- **Persistence:** save and load surrogates into the `Project`.

### 4.5 Calibration

- **Observations:**
  - enter or load observed QoIs, with noise std per observable;
  - or "generate synthetic": choose a true θ and a mesh level finer than the surrogate's (no inverse crime), run it, and add noise.
- **Model:**
  - choose the surrogates per observable;
  - options to include the surrogate predictive variance and a discretisation-bias term (from paired-level runs if available);
  - choose the calibrated parameters and their priors (from the space roles); fix the others.
- **Engines:** Laplace, adaptive Metropolis, ensemble sampler and SMC, with their settings (chains, steps, burn-in, particles, seed), running in the background with progress.
- **Views:**
  - trace plots per parameter and chain, with burn-in shaded;
  - R̂, ESS and acceptance table, with a red flag when R̂ > 1.01;
  - corner plot (1-D marginals and 2-D KDE or hexbin), with prior overlay and true θ when synthetic;
  - Laplace ellipses overlaid on MCMC samples;
  - posterior predictive of each observable against the observation;
  - posterior-predictive field map (mean and std).
- **Coverage experiment:** from a set of synthetic truths, run the coverage utility and plot empirical against nominal coverage.

### 4.6 Optimisation (design under uncertainty) — DEFERRED (phase 2, not in this work package)

Kept here for reference only. When it is picked up, the numerics go in `uqkit/optimize.py` and
the GUI part goes through `services`.

- **Back end (new, owned, tested): `uqkit/optimize.py`, solver-independent.**
  - Objective and constraint functions over surrogates.
  - Risk measures: mean, mean + kσ, VaR and CVaR_α over the uncertain parameters, by sample-average approximation with common random numbers.
  - Optimisers: deterministic (scipy L-BFGS-B or SLSQP multi-start over design variables).
  - Bayesian optimisation for a scalar objective: GP expected improvement and lower-confidence-bound acquisitions, with an optional "evaluate true solver and refit" loop.
  - Field-based objectives, for example minimise the FE-mass-weighted integral of `u_rms` over a wake region, or maximise speed uniformity downstream, through `FieldSurrogate` predictions and the weight matrix.
  - Known-answer tests: analytic functions (Branin minimum; CVaR of a Gaussian equals its closed form; SAA convergence).
- **GUI:**
  - choose design variables (role `design`), uncertain variables (role `uncertain`) and the objective (QoI or field functional, risk measure, α), plus constraints, for example C_L,rms ≤ c or St in a range;
  - run;
  - views: convergence history, acquisition and objective slices (1-D and 2-D), optimum table with predictive uncertainty, field map at the optimum, and "verify with solver" (runs the true case or a small MC around it and reports the surrogate's error at the optimum).

## 5. Architecture (files)

```
src/uqfe_workbench/
  __init__.py, __main__.py       # entry point; friendly error if the `gui` extra is missing
  services/                      # THIN ADAPTER: pure Python, no Qt; the only place that
                                 #   imports ufe / uqkit / ufe_uq
    project.py                   #   Project state, save/load (JSON+npz), export-script
    case.py                      #   parameter table, validity/regime checks, run single case
    results.py                   #   field extraction: P2 -> refined-P1 triangulation, vorticity,
                                 #   line profiles, streamline grids (via ufe.fem.evaluate)
    campaign.py                  #   spaces, designs, cost estimate, dataset browsing
    surrogates.py                #   fit/validate/predict/sensitivity wrappers over uqkit
    calibration.py               #   observations, likelihood assembly, engines, diagnostics
    runners.py                   #   process-pool runner: adjustable size, cancel, resume,
                                 #   progress/log queue, per-worker pid/CPU/RSS sampling
    logbus.py                    #   logging handler + worker log forwarding (plain Python)
    plotting/                    #   pure matplotlib (Agg-safe): fields, forces, doe,
                                 #   surrogates, calibration
  ui/                            # PySide6 only; imports services, never ufe/uqkit/ufe_uq
    app.py                       #   QApplication, main window, menus, status bar, preferences
    jobs.py                      #   QThreadPool wrappers turning services calls/callbacks
                                 #   into Qt signals; polling of services.runners
    widgets/  mpl_canvas.py, param_form.py, space_editor.py, run_table.py, ops_log.py
    tabs/     case.py, results.py, campaign.py, surrogates.py, calibration.py
tests/workbench/
  test_services_*.py             # run WITHOUT PySide6 (pure Python)
  test_ui_*.py                   # pytest-qt, QT_QPA_PLATFORM=offscreen, importorskip PySide6
docs/WORKBENCH.md                # user guide with screenshots (generated offscreen)
```

Back-end additions are allowed only as plain-Python, GUI-agnostic features with their own tests:
an optional `progress` callback in `ufe.dfg.unsteady.run_unsteady`, and, if needed, a
cancellation token or `should_stop` callable in `uqkit.study.Study.run`.

## 6. Acceptance

- **Layering and packaging:**
  - the extended independence tests pass (§2);
  - the full pre-existing test suite and `tests/workbench/test_services_*` pass in an environment without PySide6;
  - `uv sync --extra gui` enables the GUI.
- **Services tests (headless, no Qt):**
  - a level-0 steady single run gives the expected QoIs and a contour Figure;
  - P2 to refined-P1 rendering equals the nodal values at the nodes, and the obstacle is masked;
  - the vorticity of a solid-body rotation equals 2ω;
  - a 4-run campaign with 2 runners can be cancelled and resumed, keeping completed runs;
  - changing the runner count mid-campaign takes effect without losing runs;
  - GP + POD fit and validation on a small stored Dataset;
  - Laplace + short MCMC on a synthetic linear-Gaussian problem;
  - the Project survives a save/load round trip.
- **UI tests (pytest-qt, offscreen, marked `gui`, < 60 s):**
  - every tab builds and its main action completes on tiny inputs;
  - the event loop stays responsive during a job (a QTimer tick counter keeps advancing);
  - Cancel stops a campaign within a couple of seconds;
  - the ops-log table lists the running jobs and workers and is read-only, with no editable cells and no command input.
- **Quality:** no numerics in `ui` (code review plus the import rule); `ruff` clean.
- **Docs:** `docs/WORKBENCH.md` with offscreen screenshots of every tab, generated by `scripts/workbench_screenshots.py`.

## 7. Work split for parallel Sonnet workers (proposed)

| ID | Content | Depends on |
|---|---|---|
| T13-wb-services-core | `services/` project, case, results, runners (adjustable pool, cancel, resume, progress/log queue, worker stats), logbus, plotting/fields + forces; back-end hooks (`run_unsteady` progress, Study stop token) with tests | interface stubs (coordinator) |
| T14-wb-ui-shell-case-results | `ui/app`, `jobs`, widgets (mpl_canvas, param_form, ops_log, run_table), Case and Results tabs, preferences (runner caps) | T13 services API (stubs first, then real) |
| T15-wb-campaign-surrogates | `services/campaign`, `services/surrogates`, `plotting/doe` + `surrogates`; Campaign and Surrogates tabs (incl. sensitivity sub-panel) | stubs; T14 widgets |
| T16-wb-calibration | `services/calibration`, `plotting/calibration`; Calibration tab, coverage panel | stubs; T14 widgets |
| T17-wb-docs | screenshots script, `WORKBENCH.md`, end-to-end smoke test, polish pass | all |

Before dispatch, the coordinator:

1. adds the `gui` optional extra and `pytest-qt`;
2. writes the interface stubs (`services/project.py`, `services/runners.py`, `ui/jobs.py`, `ui/widgets/mpl_canvas.py`: signatures and docstrings) and the extended independence test, so T13–T16 can run in parallel;
3. logs the scope extension in telemetry.

The deferred optimisation tab (§4.6) becomes a later T18.

## 8. Decisions

Confirmed by the user:
- PySide6.
- Optimisation tab deferred.
- Adjustable runner count.
- Thin service adapter; existing packages stay installable without GUI dependencies.
- No IPython console; read-only operations/worker log.

Still open, with my default if not overridden:
- Theme: system default plus an optional dark palette.
- The GUI does not reuse the study scripts' `runs/` directories by default; it can open them read-only from the Dataset browser.
