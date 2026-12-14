# Task T07-ufe-unsteady: unsteady Navier–Stokes (BDF2), Taylor–Green, restart/status, DFG 2D-2 periodic

Context: G1 is done and committed. Use the existing APIs (read them first): `ufe.mesh` (`ufe.mesh.dfg`:
`make_reference_mesh`, `make_dfg_mesh`, `ObstacleGeometry`, `MeshInvalidError`; `ufe.mesh.simple`),
`ufe.fem` (P2Space/P1Space isoparametric Taylor–Hood, assembly incl. `ConvectionAssembler` with a reused
sparsity pattern, `apply_dirichlet`, norms, evaluate), `ufe.ns.stokes`, and the frozen case contract
`ufe/dfg/case.py` (DFGConfig with `mode="unsteady"`, `dt`, `t_end`, `extra`; RunStatus; RunResult; inflow
profile — do not edit it; ask if it must change). Velocity layout `[u_x all P2 dofs, u_y all P2 dofs]`.

Another worker (T06) concurrently writes the steady solver and `src/ufe/dfg/qoi.py` (it writes qoi.py
first) with: `ForceEvaluator(V, Q, nu, tag="obstacle").forces(u, p, dudt=None) -> (F_D, F_L)` (volume
form, `dudt` adds the inertia term), `coefficients(F_D, F_L, U_mean, D=0.1)`,
`probe_vertices(mesh, geometry)`, `pressure_difference(mesh, geometry, p)`, and `src/ufe/ns/bc.py` (DFG
Dirichlet data). Import and use those; do not edit them (report problems instead). Start with the parts
that do not need them (time stepper, Taylor–Green).

Own these files: `src/ufe/ns/unsteady.py`, `src/ufe/dfg/unsteady.py`, `src/ufe/dfg/checkpoint.py`,
`src/ufe/dfg/periodic.py` (cycle detection and statistics), tests `tests/ufe/test_ns_unsteady.py`,
`tests/ufe/test_dfg_unsteady.py`, scripts `scripts/dfg_2d2.py` writing `docs/verification/dfg_2d2.md`.

Required
1. Time stepper: BDF2 (BDF1/Crank–Nicolson start), convection linearised by second-order extrapolation
   u* = 2u^n − u^{n−1} (semi-implicit Oseen step: one linear solve per step), Taylor–Hood, do-nothing
   outflow. Per-step cost matters (campaigns of 10²–10³ runs, SPEC §1): reuse the convection sparsity
   pattern; consider factorising and reusing an LU for several steps as a preconditioner for GMRES/BiCGStab
   (or any owned scheme) instead of a fresh LU every step — measure and choose. Report per-step cost on
   levels 0, 1, 2.
2. Taylor–Green vortex (exact unsteady NS solution, decaying) on a square with exact time-dependent
   Dirichlet data: show temporal order 2 (fine spatial mesh, dt halving; fast test with 3 dt values, order
   within ±0.3) and report the table.
3. Robustness and identity (SPEC S-h): blow-up detection (NaN/inf or |u| > 10·U_max, or linear-solver
   failure) -> RunStatus.DIVERGED with time of failure; checkpoint/restart every N steps keyed by
   `config.hash()` (atomic npz writes: state u^n, u^{n−1}, p, t, step, accumulators); a run restarted from a
   checkpoint produces bit-identical final results to an uninterrupted run (test it on a short run).
4. DFG 2D-2 driver `run_unsteady(config, checkpoint_dir=None) -> RunResult`: start from the steady
   (or Stokes) solution (perturb symmetric start if needed to trigger shedding), integrate until the
   periodic state is reached (cycle detection on C_L: period and amplitude change between successive cycles
   below a tolerance for several cycles), then measure over K full periods. Scalars: `C_D_max`, `C_D_mean`,
   `C_D_amp`, `C_L_max`, `C_L_amp`, `C_L_rms`, `St` (= D f / U_mean, D = 0.1), `dp_half` (Δp at half a
   period after the C_L maximum, interpolated in time), `dp_mean`, `t_periodic` (time to reach periodic state),
   `shedding` (1.0/0.0). If the flow stays steady (sub-critical) the run is OK with `shedding = 0`, amplitudes 0,
   St = 0 and a note in info. If periodicity is not reached by a max time -> NOT_CONVERGED.
   Phase-independent fields (SPEC S-g, accumulate on the fly over the K measured periods): time-mean `u_x_mean`,
   `u_y_mean`, `p_mean`; RMS fluctuation `u_rms` (sqrt of mean |u − ū|²) and `p_rms`; first-harmonic amplitude of
   v at the shedding frequency `v_h1_amp` (|∫ v e^{−iωt} dt| normalised). Time histories (t, C_D, C_L, Δp) in info.
5. DFG 2D-2 (U_max = 1.5, Re = 100) results on levels 0, 1, 2 with dt study (at least two dt per level):
   C_D,max, C_L,max, St, Δp(half period) vs the Schäfer–Turek (1996) intervals C_D,max ∈ [3.22, 3.24],
   C_L,max ∈ [0.99, 1.01], St ∈ [0.295, 0.305], Δp ∈ [2.46, 2.50]; FEATFLOW reference Q2/P1 level 6
   dt=1/200: C_D,max 3.2200, C_L,max 0.9859, St 0.30188. ACCEPTANCE: every quantity inside its interval on
   the finest delivered level (if level 2 is insufficient, coordinate via your report: T06 may add a finer
   mesh level). Report wall time per run per level and the chosen default dt rule per level (campaign level 0
   must be cheap: target < ~5 min per 2D-2 run on one core). Finest-level acceptance as a
   `@pytest.mark.slow` test; fast tests use short runs on level 0 (and tiny meshes) only.

Keep fast tests < 20 s total. Run long DFG computations in the background (nohup ... & with logs in /tmp or
scripts output) and poll them; record results into docs/verification/dfg_2d2.md via the script.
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
