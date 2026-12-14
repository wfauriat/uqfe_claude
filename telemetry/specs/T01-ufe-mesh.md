# Task T01-ufe-mesh: DFG channel mesh generator with topology-preserving geometry morphing

Own these files (create them): `src/ufe/mesh/dfg.py`, `src/ufe/mesh/morph.py`, `src/ufe/mesh/quality.py`,
`tests/ufe/test_mesh_dfg.py`, `scripts/plot_meshes.py`. Do not edit `src/ufe/mesh/core.py` (frozen `Mesh`
contract; use it as is) nor `src/ufe/mesh/simple.py` (owned by another worker). You may add exports to
`src/ufe/mesh/__init__.py` only by appending lines.

Domain (SPEC §3): channel [0, 2.2] x [0, 0.41], obstacle centred (0.2, 0.2), reference = circle of diameter 0.1.
Tags: `inflow` (x=0), `outflow` (x=2.2), `wall` (y=0 and y=0.41), `obstacle`.

Required API
- `ObstacleGeometry` frozen dataclass: `xc=0.2, yc=0.2, a=0.05, b=0.05, angle=0.0` (semi-axes along the
  rotated local axes, angle in radians). Method `boundary_point(t)` (parametric angle t -> point on the
  ellipse) and `projector(points)` (map points near the boundary onto the ellipse; parametric-angle
  projection in the local frame is fine). Circle = a == b.
- `make_reference_mesh(level: int) -> Mesh` for the reference circle, deterministic, cached per level
  (functools cache), levels 0, 1, 2 at least (0 = cheap campaign level, 2 = finest verification level).
  `mesh.curves[obstacle_tag]` must be the circle projector. Front and rear points (0.15, 0.2), (0.25, 0.2)
  must be mesh vertices (pressure probes).
- `make_dfg_mesh(level: int, geometry: ObstacleGeometry | None = None) -> Mesh`: reference mesh morphed to
  `geometry` with IDENTICAL topology (same vertices count/order, same triangles) for every geometry, so
  nodal fields are comparable across samples. `curves[obstacle_tag]` = the geometry's projector.
- `MeshInvalidError(ValueError)` raised when a morphed mesh is invalid (inverted triangles, quality below a
  documented threshold, obstacle too close to a wall/outside a documented validity box).
- `quality.py`: per-triangle quality (e.g. normalized 4*sqrt(3)*A / sum(l^2)), min angle, h stats;
  `mesh_stats(mesh) -> dict`.

Design guidance (your choices, document them in the module docstring and report them)
- Suggested approach: a structured O-grid (boundary-layer ring) of a few layers around the obstacle,
  with geometric growth, then points distributed in the rest of the channel according to a size field
  (fine near the ring and in the wake x in [0.25, ~1.0], coarser upstream and downstream), all points
  triangulated with `scipy.spatial.Delaunay`, triangles inside the obstacle removed, light Laplacian
  smoothing of unstructured interior points. Ensure every obstacle chord is a Delaunay edge (first layer
  far enough). Any robust approach is fine provided it is owned code.
- Size targets (to be tuned later by the solver worker; expose a size/scale knob): level 0 ≈ 2–4k
  triangles with ~ 64-96 points on the obstacle, level 1 ≈ 2.5-4x more, level 2 ≈ 2.5-4x more again.
  Refinement must be strong near the obstacle (P2 Taylor–Hood will be used for drag/lift to ~0.5 %).
- Morphing: reference obstacle vertex at polar angle phi maps to the new boundary point (same angle
  parameterisation, so the front/rear probe vertices remain at parametric angles pi and 0); extend the
  displacement smoothly to the interior by solving a P1 Laplace or linear-elasticity problem (own tiny
  assembly with scipy.sparse, stiffness optionally scaled by 1/area for robustness) with zero displacement on
  the channel walls/inflow/outflow. Must take < 0.5 s on level 0.
- Validity box to support and test (all corners must give valid meshes on levels 0 and 1): radius
  (circle) 0.035–0.065; yc 0.15–0.25; ellipse aspect b/a in [0.5, 2] at fixed area pi*0.05^2;
  angle in [-pi/4, pi/4]; and combinations of extremes. Document the box.

Tests (tests/ufe/test_mesh_dfg.py, fast): validate() passes per level; tag names; probe vertices exist;
determinism; triangle count grows with level; polygon area ≈ channel area − obstacle area (tolerance
appropriate to chords); morph keeps topology and puts obstacle vertices on the ellipse; box corners valid;
an obstacle touching the wall raises MeshInvalidError; morph timing.

Script `scripts/plot_meshes.py`: writes `docs/figures/mesh_level{0,1,2}.png` (full + zoom near obstacle) and one
morphed example; print mesh_stats table and generation times per level.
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
