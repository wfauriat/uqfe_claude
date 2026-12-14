# Task T02-ufe-fem: finite-element core (P1/P2, isoparametric), assembly, Stokes, verification

Own these files (create them): `src/ufe/fem/*.py` (e.g. quadrature.py, basis.py, space.py, assembly.py,
norms.py, evaluate.py), `src/ufe/mesh/simple.py`, `src/ufe/ns/__init__.py`, `src/ufe/ns/stokes.py`,
`tests/ufe/test_fem_*.py`, `scripts/verify_fem.py`. Do not edit `src/ufe/mesh/core.py` (frozen `Mesh`
contract) nor `src/ufe/mesh/dfg.py|morph.py|quality.py` (another worker). You may append exports to
`src/ufe/mesh/__init__.py`.

Element choice (fixed): Taylor–Hood P2/P1 on triangles with isoparametric P2 geometry: every element is
mapped by its 6 P2 geometry nodes; edge midpoints of boundary edges whose tag is in `mesh.curves` are moved
by `mesh.curves[tag](midpoints)` onto the exact curve. DoF numbering: P2 = vertices 0..nv-1 then edges
nv..nv+ne-1; vector velocity = [u_x all dofs, u_y all dofs]; pressure = P1 on vertices.

Required (all vectorised over elements; batched Jacobians (nt, nq, 2, 2))
- `quadrature.py`: symmetric triangle rules (e.g. Dunavant/Strang–Fix, cite) exact to degree >= 8;
  1-D Gauss–Legendre for edges.
- `basis.py`: P1 and P2 Lagrange basis values and reference gradients.
- `space.py`: `P2Space(mesh)` — edges array, triangle->6 dofs map, P2 node coordinates (curved),
  `boundary_dofs(tag_name)`, `geometry` (per-element 6 geometry nodes), precomputed quadrature data
  (det J, inverse-transposed J, physical quad points) for a chosen quad degree; `P1Space(mesh)` sharing the
  same isoparametric geometry. Option `curved=False` (straight midpoints) for comparison.
- `assembly.py`: scalar mass (P2,P2), (P1,P1); stiffness/Laplacian; divergence B (P1 x [P2,P2]) with
  sign convention documented; load vector from a callable f(x, y); convection matrix C(w) for a given P2
  vector field w: ∫ (w·∇u)·v; the Newton term ∫ (u·∇w)·v (block 2x2); a fast path where C(w) is
  assembled via a precomputed sparsity pattern / COO index arrays reused every call (this will be called
  every time step: measure and report its cost on a ~20k-triangle mesh). Also boundary edge integrals:
  `assemble_boundary_mass/load` on a tag (needed for do-nothing BC tests and forces later).
- Dirichlet BC application by lifting/elimination on a saddle-point system (helper that works for the block
  [[A, B^T], [B, 0]] system), interpolation of callables at P2 nodes.
- `norms.py`: L2 and H1-seminorm errors of a P2/P1 FE function vs exact callables (high-order quadrature on
  the isoparametric geometry).
- `evaluate.py`: evaluate a P1/P2 FE function at arbitrary points (point location via cKDTree on centroids +
  barycentric check on the P1 triangle; fine for points not adjacent to curved edges, document it); also
  return gradients.
- `ns/stokes.py`: `solve_stokes(...)` steady Stokes with Dirichlet velocity on given tags, do-nothing
  elsewhere, pressure fixed by zero-mean (or pinned) when all boundaries are Dirichlet; sparse direct solve
  (scipy splu).
- `mesh/simple.py`: structured `unit_square(n)` (tags: `bottom`, `right`, `top`, `left`), and a disk or
  annulus mesh (tag `circle`/`inner`/`outer`) with exact circle projectors in `curves`, generated with
  refinement parameter n.

Verification (SPEC §5; fast tests with 3–4 refinement levels; assert observed orders within ±0.2):
1. Poisson P1 and P2 manufactured solution on the square: L2/H1 orders 2/1 and 3/2.
2. Stokes Taylor–Hood manufactured solution on the square: velocity L2 3, H1 2; pressure L2 2.
3. Curved boundary: P2 Poisson (or Stokes) on the disk with exact Dirichlet data: straight-sided geometry
   loses the optimal L2 order (expect ~2), isoparametric restores 3.
4. Mass matrix integrates area exactly (disk area converges at the right rate); B annihilates constant
   pressure appropriately; C(w) is skew for divergence-free w with zero boundary values.
Script `scripts/verify_fem.py`: prints the convergence tables in markdown (h, errors, orders) and writes them
to `docs/verification/fem_convergence.md`.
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
