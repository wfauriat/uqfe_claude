# Build log

Coordinator: Claude Opus 5.5; workers: Claude Sonnet 5.5 sub-agents (effort medium).
Task IDs match `telemetry/ledger.jsonl` and `telemetry/specs/`.

## G0 — scaffold (coordinator)
* uv environment (Python 3.13), `pyproject.toml`, ruff + pytest config (`-m 'not slow'` default).
* Frozen contracts: `ufe.mesh.Mesh`, `uqkit.model` (Model/ModelResult/Status), layout in DESIGN.md.
* Independence test: `tests/test_independence.py`.

## Reference data check (T00)
FEATFLOW DFG pages (TU Dortmund, benchmarks 1 and 2) checked: Re = Ū D/ν with Ū = 2U_max/3 (mean
velocity), cylinder centre (0.2, 0.2), D = 0.1, do-nothing outflow ν∂ₙu − pn = 0, forces from
σ = ν∇u − pI. 2D-1 high-accuracy values (Nabh 1998): C_D = 5.57953523384, C_L = 0.010618948146,
Δp = 0.11752016697. The 1996 min/max intervals are not on those pages; they are taken from
Schäfer & Turek (1996), Notes Numer. Fluid Mech. 52, 547–566, Table 4 (as reproduced in SPEC §3), and are
consistent with the Nabh values and with the FEATFLOW Q2/P1disc 2D-2 results (St ≈ 0.3019,
C_L,max ≈ 0.986, C_D,max ≈ 3.22).

## G1 — wave 1 (T01–T05, five parallel Sonnet workers)
* T01 mesh: O-grid rings + size-field (DistMesh-style) points + Delaunay; levels 0/1/2 =
  2833/8212/26158 triangles; topology-preserving morphing by 1/area-weighted P1 Laplace extension
  in 4 increments. Coordinator fixed a bug in `triangle_min_angle` (returned the supplement).
* T02 FE: Taylor–Hood P2/P1, isoparametric; measured orders P2 Poisson 3/2, Stokes u 3/2, p 2;
  disk: straight-sided L2 order 2.03 vs isoparametric 3.04. Note: a straight-sided test with exact
  data on chords also gives order 3, so the test uses data vanishing on the true circle.
* T03 uqkit core: spaces, hashing, DOE, Dataset, resumable process-pool Study.
* T04 surrogates: weighted POD, GP (universal kriging, closed-form LOO), PCE (LS/OMP), field
  surrogate, CV/learning curves.
* T05 SA/calibration: Sobol (Saltelli/Jansen + bootstrap), Morris, Laplace, adaptive Metropolis,
  affine-invariant ensemble, tempered SMC, R̂/ESS, coverage.
* Gate G1 passed: 98 fast tests in 14.5 s, ruff clean.

## G2 — solvers and DFG benchmark (T06, T07, in parallel)
* T06 steady: Picard → Newton (quadratic), volume-form forces; Kovasznay orders u 3/2, p 2;
  2D-1 inside all intervals on levels 0, 1, 2 (level 2: C_D 5.57952, rel. err 2e-6 vs Nabh).
* T07 unsteady: BDF2 semi-implicit (extrapolated convection), GMRES preconditioned by a reused LU
  (refreshed on schedule / when GMRES > 6 its) — 0.12 s/step on level 0 vs 0.19 s with fresh LU.
  Taylor–Green temporal order → 2.01. 2D-2 on level 2 inside all intervals at dt = 1/200 and 1/400;
  level 1 dt = 1/400 has C_L,max = 0.9898 (just below 0.99); level 0 is the campaign level
  (C_L,max −3 %, others within 1 %). Restart from checkpoints bit-identical.
* Issue: T07's fast tests take ~15 s unloaded / 37 s under load (restart test 19 s).
* Gate G2 passed (sensitivity + calibration verified on synthetic data in G1/T05).

## G3 — adapter + steady end-to-end study (T08, T09)
* T08 adapter `ufe_uq.CylinderModel`: parameter mapping, status mapping, FE-mass field weights on
  the reference geometry; pool robustness (invalid geometry rows recorded, study continues).
  Cost: level-0 steady ≈ 2.5 s; throughput saturates ≈ 3 runs/s at 8 workers (memory-bound).
* T09 steady study (5 parameters, Re 9.5–38): every scalar and field learnable (test Q² ≥ 0.9999),
  Sobol indices of U_max and ν equal for dimensionless outputs (dimensional-analysis check passed),
  calibration against level-1/2 truths with surrogate variance + discretisation-bias term;
  coverage 0.96 at nominal 95 % (realistic noise).
* **Bug found by T09 (rework):** `ufe.dfg.steady._setup` cached the SteadyNS problem (which holds
  the Dirichlet data) under a key without `U_max` → same-geometry runs with different U_max in one
  process silently reused the first inflow (status OK!). Corrupted 4/448 Saltelli and 7/120 Morris
  rows in T09's first pass; T09 re-ran them with a cache-clearing wrapper. Coordinator fixed the
  key and added a regression test. T10/T11 unaffected (fixed U_max / unsteady driver).
* Resource incident: pool workers inherited multi-threaded BLAS (load 31 on 20 threads);
  workers were told to export single-thread BLAS env vars. Lesson: `uqkit.study` sets threads in
  the worker initialiser, but scripts that fit surrogates in the parent still need the env vars.
* Gate G3 passed.

## G4 compute dial-down (user request, mid-run)
T11 re-scoped while running: the 192-point Sobol training sequence is split into 128 train and
64 held-out test points (no separate test campaign); Morris screening on the best surrogate with a
small solver spot-check; level-1 calibration truths capped at the 12 already queued (coverage
reported with binomial uncertainty). Verification acceptance (DFG intervals, convergence orders,
synthetic known answers) was already met in G1–G2 and is unaffected. Estimated saving 30–45 min.
* Second cut (user decision): the unsteady study is level-0 only. Paired level-0/level-1
  verification runs were dropped, and level-1 runs are kept only as calibration truths (completed or
  near-complete ones; the rest cancelled). The discretisation-bias term comes from any completed pairs,
  or else from the measured level-0-vs-finest DFG 2D-2 deviations.

## G4 — shedding onset (T10) and periodic study (T11, in progress)
* T10: linear stability of the steady solution (generalized eigenproblem J q = λ M q, ARPACK
  shift-invert, k = 2 per shift; k = 4–6 converged far slower). Re_c = 48.98 (level 0) / 48.99
  (level 1), St_c = 0.268 for the reference geometry; 83-point map over the 5-D box gives Re_c
  36.6–76.3 (aspect ratio dominates). Unsteady confirmation at Re 44/48/52/58 (amplitude fit 48.7).
  Steady-study box vs onset: 0 of 4·10⁵ MC draws above Re_c (margin ≈ 6 Re units), so the early
  worry that the steady study straddled the onset was unfounded: the low Re_c values come from
  aspect/angle variations that the steady study does not use.
* Resource incidents (coordinator monitoring): (1) CPU oversubscription, load 31 on 20 threads:
  pool workers inheriting multi-threaded BLAS, several stages launched concurrently; (2) memory, 1.5 GB
  available and swap 3.1/4 GB: T10's stability pool workers grew to 2–2.7 GB each (pool reused workers,
  caches accumulated) → fixed with `maxtasksperchild=1` and 2 processes. A coordinator `kill` was first
  blocked by the auto-mode permission check, then user-approved; by then T10 had stopped the pool itself.
* Mid-run re-scopes of T11 (user decisions): see "G4 compute dial-down" above; final cut: level-0
  data stopped at 160 runs (128 train + 32 test), analysis trimmed (one Sobol map, single learning-curve
  fits, phase hazard from stored data). T10 told to stop its level-1 check and long validation run.

## WP5 — workbench GUI (user-requested extension beyond SPEC §9)
* Spec drafted by the coordinator (`docs/plans/WP5-workbench-gui.md`), revised with the user:
  PySide6, optional `gui` extra (core packages install without Qt), thin `services` layer (no Qt; the
  only workbench code importing ufe/uqkit/ufe_uq) under a `ui` layer, adjustable runner count,
  read-only operations log, optimisation tab deferred. Layering enforced by tests.
* Four parallel workers (T13 services core + back-end hooks, T14 shell/Case/Results, T15
  Campaign/Surrogates, T16 Calibration), coded against coordinator-written frozen stubs; all integrated
  against the real RunnerPool without API mismatches. Back-end additions: `run_unsteady(progress=...)`,
  `Study.run(should_stop=...)`, `CylinderModel.progress` (defaults unchanged, tested).
* T17 (polish + screenshots + WORKBENCH.md) running.
* T11 finished: box Re 80–140, inflow_asym ±0.2, radius 0.04–0.06, yc 0.18–0.22 (Re/Re_c ≥ 1.45 for
  these circular geometries, so Re = 80 was kept instead of the 100 recommended for the full 5-D box);
  160 level-0 runs, 0 failures; GP test Q² ≥ 0.9994 for scalars and fields; phase hazard shown
  (instantaneous C_L / v' Q² ≈ 0); calibration against level-1 truths with a level-0→1 bias term
  (+0.6–5.3 %); coverage over 10 truths consistent with nominal (wide binomial CIs).
* Gate G4 passed. Remaining issue noted by T11: the unsteady CylinderModel stores the per-step
  history in `info` (~1 MB JSON per run in Study directories).
* T17: workbench integration polish (one surrogate record format shared by Surrogates and Calibration,
  project notifications, de-duplicated triangulation, runnable export scripts, shared test fixtures:
  workbench tests 63 → 35 s), offscreen screenshots and `docs/WORKBENCH.md`. Re-spec v2 (user request):
  animated snapshot history — opt-in `extra["snapshots"]` in `run_unsteady` (phase-aligned "period"
  or "uniform" frames, float32, included in checkpoints, default runs bit-identical) and a player in
  Results (single gouraud tripcolor updated by `set_array`, ≈ 28 ms per frame on level 0).
* Coordinator housekeeping: stopped two never-ending watcher loops left by T07 and T10 (they kept the
  agents in "waiting on background work").

## Final state
* Fast suite: 227 passed, 1 skipped (Qt fallback), 3 slow deselected, 85 s wall on an idle machine with
  `OMP_NUM_THREADS=1` (target < 2 min); ruff check + format clean.
* Open issues: unsteady `CylinderModel` stores the per-step history in `info` (~1 MB JSON per Study run);
  level-1 Re_c sensitivity checked at 8 of 83 onset-map points; periodic-study test set is 32 points;
  calibration coverage over 10–24 truths has wide binomial CIs; optimisation tab (U-h) and multi-fidelity
  (U-i) stretch goals not done; G5 stretch: Newton (done), linear stability (done), parametric derivatives
  not done.
