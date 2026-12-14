# Design note

Status: architecture and contracts fixed at G0 by the coordinator; numerical sections are filled
in by the workers as modules land.

## Repository layout

```
src/ufe/        2D FE Navier–Stokes solver (never imports uqkit)
  mesh/         Mesh container (core.py), generators: simple test meshes, DFG channel mesh, morphing
  fem/          quadrature, P1/P2 Lagrange bases, isoparametric P2 geometry, DoF maps, assembly
  ns/           Stokes / steady NS (Picard+Newton) / unsteady NS (BDF2), boundary conditions
  dfg/          DFG case configuration, QoIs (forces, Δp, L_a, St), run driver, restart, hashing
src/uqkit/      solver-independent UQ library (never imports ufe)
  model.py      Model / ModelResult / Status contract
  space.py      distributions, parameters, roles, canonical coordinates
  data.py       Dataset container (scalars + fields + status), save/load
  study.py      resumable parallel study runner (local process pool)
  doe.py        MC, LHS, Sobol (QMC), Saltelli/Sobol-index designs, Morris trajectories
  reduction.py  weighted POD
  surrogates/   GP, PCE, field surrogate, cross-validation metrics
  sensitivity.py Sobol (first/total + CIs), Morris, per-node field Sobol
  calibration/  likelihood (noise + surrogate variance), Laplace, MCMC, SMC, diagnostics
src/ufe_uq/     adapter: ufe run -> uqkit ModelResult (the only module importing both)
tests/          fast tests (< 2 min); slow benchmarks marked @pytest.mark.slow
scripts/        benchmark, verification and study drivers
```

## Frozen contracts

### Mesh (`ufe/mesh/core.py`)
P1 triangulation: `points (nv,2)`, CCW `triangles (nt,3)`, tagged `boundary_edges`. Tag names for
the DFG domain: `inflow`, `outflow`, `wall` (top and bottom), `obstacle`. Curved boundaries are
described by `curves[tag] = projector(points) -> points on the exact curve`; the FE layer builds
P2 midpoints and projects those on curved tags (isoparametric P2 geometry).

### Discretisation
* Taylor–Hood P2/P1 (inf–sup stable), isoparametric P2 geometry for curved boundaries.
* P2 DoF numbering: vertices `0..nv-1` then edges `nv..nv+ne-1` (edge order from `ufe.fem`).
  Velocity unknown vector `[u_x (all P2 dofs), u_y (all P2 dofs)]`, pressure on P1 vertices.
* Fields handed to UQ are nodal vectors on a fixed topology; their weight matrix is the FE mass
  matrix of the corresponding space on the reference geometry.

### Model contract (`uqkit/model.py`)
`model(params: dict[str, float]) -> ModelResult(status, scalars, fields, info)`; models are
picklable so they run in process pools. Field models also expose `field_weights(name)`.
`Status`: OK, DIVERGED, NOT_CONVERGED, INVALID_INPUT, TIMEOUT, ERROR. UQ methods drop
non-OK rows by default and report how many were dropped.

### uqkit array conventions
Surrogates, sensitivity and calibration operate on numpy arrays: inputs `X (n, d)` in physical
units unless a function says otherwise; `ParameterSpace.to_unit / from_unit` maps to and from
the canonical unit hypercube `[0,1]^d` (via marginal CDFs; independent marginals).
Surrogates follow `fit(X, y) -> self`, `predict(X, return_std=False)`.

## Numerical choices
(filled in as modules land)
