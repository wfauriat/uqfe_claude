# Task T06-ufe-steady: steady Navier–Stokes (Picard + Newton), forces/probes/recirculation, Kovasznay, DFG 2D-1

Context: G1 is done and committed. Use the existing APIs (read them first): `ufe.mesh` (Mesh, `ufe.mesh.dfg`:
`make_reference_mesh`, `make_dfg_mesh`, `ObstacleGeometry`, `MeshInvalidError`; `ufe.mesh.simple`),
`ufe.fem` (P2Space/P1Space isoparametric Taylor–Hood, assembly incl. `ConvectionAssembler` convection/newton,
`apply_dirichlet`, boundary quadrature, norms, evaluate), `ufe.ns.stokes`, and the frozen case contract
`ufe/dfg/case.py` (DFGConfig, RunStatus, RunResult, inflow profile — do not edit it; ask if it must change).
Another worker (T07) concurrently writes the unsteady solver and will import YOUR `ufe/dfg/qoi.py`:
WRITE `qoi.py` FIRST (within your first steps) with exactly this public API, then refine it:

```python
class ForceEvaluator:
    def __init__(self, V: P2Space, Q: P1Space, nu: float, tag: str = "obstacle"): ...
    def forces(self, u: np.ndarray, p: np.ndarray, dudt: np.ndarray | None = None) -> tuple[float, float]:
        """(F_D, F_L) exerted by the fluid on the obstacle, volume-integral (residual) form:
        test function = unit vector on obstacle dofs, 0 elsewhere (e.g. John 2004 / Braack-Richter);
        dudt (P2 vector, same layout as u) adds the inertia term for unsteady flows."""
def coefficients(F_D: float, F_L: float, U_mean: float, D: float = 0.1) -> tuple[float, float]
def probe_vertices(mesh: Mesh, geometry: ObstacleGeometry) -> tuple[int, int]  # front, rear vertex ids
def pressure_difference(mesh, geometry, p) -> float  # p(front) - p(rear)
def recirculation_length(V, u, geometry) -> float  # wake length from the rear point along the axis
```
Velocity layout: `[u_x (all P2 dofs), u_y (all P2 dofs)]`; pressure P1 on vertices.

Own these files: `src/ufe/dfg/qoi.py`, `src/ufe/ns/steady.py`, `src/ufe/ns/bc.py` (DFG Dirichlet data
from a DFGConfig: inflow profile on `inflow`, zero on `wall` and `obstacle`, do-nothing on `outflow`),
`src/ufe/dfg/steady.py` (driver `run_steady(config: DFGConfig) -> RunResult`), tests
`tests/ufe/test_ns_steady.py`, `tests/ufe/test_dfg_steady.py`, script `scripts/dfg_2d1.py` writing
`docs/verification/dfg_2d1.md`. You may add a finer mesh level (e.g. level 3) or tune parameters of levels
>= 3 in `src/ufe/mesh/dfg.py`, but do NOT change levels 0–2 (others depend on them); keep
`tests/ufe/test_mesh_dfg.py` green.

Required
1. Steady NS solver `solve_steady_ns(V, Q, nu, dirichlet, ...)`: Picard (Oseen) iterations from the Stokes
   solution, switching to Newton when the residual is small; optional Reynolds continuation for robustness;
   returns velocity, pressure, residual history, iterations, converged flag. Newton must show quadratic
   convergence (test it on the residual history). Non-convergence -> RunStatus.NOT_CONVERGED, never NaN
   flagged OK. Sparse direct solves (scipy splu/spsolve).
2. Kovasznay flow (Kovasznay 1948) at Re = 40 on [-0.5, 1] x [-0.5, 1.5] with exact Dirichlet data (and
   pressure fixed by mean) on a `unit_square`-type mapped mesh: velocity L2 order 3, H1 order 2,
   pressure L2 order 2 (fast test, 3–4 levels, orders within ±0.25).
3. Forces by the volume (residual) formulation; check: on level 0, C_D within ~1–2 % of 5.5795; a
   boundary-integral evaluation computed for comparison only (report both).
4. `run_steady(config)`: mesh via `make_dfg_mesh(config.level, config.geometry())` (MeshInvalidError ->
   INVALID_INPUT), solve, return RunResult with scalars `C_D, C_L, dp, L_a, Re` and fields `u_x, u_y`
   (P2 nodal values, length = n P2 dofs) and `p` (P1), plus info (wall time, iterations, n_dofs, residual).
   Cache the FE spaces/assembled constant matrices per (level, geometry) only within a process.
   Coefficients use U_mean = 2 U_max / 3 and D = 0.1 (reference diameter, documented).
5. DFG 2D-1 (U_max = 0.3, Re = 20) on levels 0, 1, 2 (and finer if you add one): table of C_D, C_L, Δp,
   L_a, relative errors vs Nabh (1998) values C_D = 5.57953523384, C_L = 0.010618948146,
   Δp = 0.11752016697 and vs the Schäfer–Turek (1996) intervals C_D ∈ [5.57, 5.59], C_L ∈ [0.0104, 0.0110],
   L_a ∈ [0.0842, 0.0852], Δp ∈ [0.1172, 0.1176]; dofs and wall time per level.
   ACCEPTANCE: every quantity inside its interval on the finest delivered level. If level 2 is not enough,
   add a finer level (keeping the generator's design), and report the cost. Encode the finest-level check
   as a `@pytest.mark.slow` test; a fast test checks level 0 within loose tolerances (C_D 2 %, Δp 2 %).
6. Measure and report the level-0 steady run cost (target: a few seconds).

Keep fast tests < 20 s total. Long runs: run them in the background or with generous timeouts; write
results into docs/verification/dfg_2d1.md via the script.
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
