# Task T13-wb-services-core: workbench services core (runners, project, case, results, logbus, field plots)

Own: `src/uqfe_workbench/services/{runners,project,case,results,logbus}.py`,
`services/plotting/{fields,forces}.py`, `tests/workbench/test_services_core.py`,
`tests/workbench/test_plotting_fields.py`. Allowed back-end additions (plain Python, tested, GUI-agnostic):
(a) optional `progress: Callable[[dict], None] | None = None` argument to
`ufe.dfg.unsteady.run_unsteady` (called every N steps with {"t", "step", "C_D", "C_L"}) — add a test in
`tests/ufe/test_dfg_unsteady.py` (append only); (b) optional stop/cancel support in `uqkit.study.Study.run`
(e.g. `should_stop: Callable[[], bool] | None`, completed runs kept) — test appended to
`tests/uqkit/test_study.py`. Pass the progress callback through `ufe_uq.CylinderModel` only if needed
(keep the default behaviour unchanged).

Implement (see the plan §2, §4.1–4.2, §5, §6):
- `runners.RunnerPool` per the frozen stub: process pool (spawn/forkserver, 1 BLAS thread per worker),
  single runs and resumable campaigns (uqkit Study semantics; runs stored in the campaign directory),
  adjustable `set_n_runners` applied at the next scheduling point without losing completed runs, cancel
  within ~2 s, non-blocking `poll()` of events through a multiprocessing queue (status/progress/log/result/
  error), worker stats (pid, CPU %, RSS from /proc; no psutil), memory guard helper
  `estimate_max_runners(rss_per_worker_mb)` (70 % of MemAvailable), default runner count
  `default_n_runners()` = min(8, physical_cores // 2).
- `logbus`: logging handler collecting records from services + worker-forwarded records into a bounded
  ring buffer, `records(since=...)` for the UI; level filter; `save(path)`.
- `project.Project` per the stub: subscribe/notify, save/load (JSON + npz; surrogate/calibration objects
  pickled with a version tag), `export_script(kind, name)` producing runnable plain-Python scripts.
- `case`: declarative parameter table (name, label, unit, default, min, max, step, tooltip) for the adapter
  parameters (Re or U_max, nu, inflow_asym, xc, yc, radius, aspect, angle, dt, t_end) + mode + level;
  `derived(params)` (Re, U_mean); `validate(params) -> list[str]` (geometry via ufe.mesh.dfg.check_geometry,
  ranges); `regime(params)` from `docs/results/onset/onset.json` if present ("steady" / "near onset" /
  "shedding" with Re_c estimate); presets (DFG 2D-1, 2D-2); `preview_geometry(params, level)` returning
  obstacle outline, channel box, inflow profile arrays and the morphed mesh (points, triangles);
  `RunRecord` (config dict + hash, status, scalars, fields, histories, info, mesh level) and
  `run_case(params, level, mode, extra, progress=None) -> RunRecord` (used inside runner workers).
- `results`: `refined_triangulation(level, geometry_params)` splitting each P2 triangle into 4 using its
  (curved) edge nodes, mapping P2 nodal values directly and P1 values by interpolation; `field_names(record)`;
  `get_field(record, name)` (u_x, u_y, speed, p, vorticity, and unsteady mean/rms/harmonic fields);
  `line_profile(record, name, p0, p1, n)`; `streamline_grid(record, nx, ny)` (u, v on a regular grid via
  ufe.fem.evaluate, NaN inside obstacle); `qoi_table(record)` with DFG reference intervals + pass/fail
  when the case is a DFG preset (cite Schäfer & Turek 1996; values as in docs/VERIFICATION.md).
- `plotting/fields.py`: `plot_field(fig, tri, values, *, cmap, levels, symmetric, isolines, mesh_overlay,
  zoom, obstacle_outline, streamlines)`, `plot_geometry_preview(fig, preview)`,
  `plot_line_profile(fig, ...)`; `plotting/forces.py`: `plot_histories(fig, t, C_D, C_L, dp, window)`,
  `plot_spectrum(fig, t, C_L)`.
Acceptance tests (no Qt): refined triangulation reproduces nodal values at nodes; obstacle masked; vorticity of
a solid-body rotation = 2ω; level-0 steady run_case gives C_D within 2 % of 5.58 and a Figure renders
(Agg); RunnerPool: 4-run campaign with 2 runners, cancel then resume keeps completed runs; set_n_runners
mid-campaign works; poll() never blocks; Project save/load round trip; export_script output runs
(syntax-check with compile(); run one tiny one).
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
