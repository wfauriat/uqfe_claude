# Design note

Status: architecture and contracts fixed at G0 by the coordinator; numerical choices and the data
contract details written at G4 (task T12) from the code and the verification results. Numbers come
from `docs/verification/*` and the study reports; placeholders mark what the G4 studies decide.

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

## Architecture

```
                       uqkit (no ufe import)                     ufe (no uqkit import)
 ┌─────────────────────────────────────────────┐   ┌──────────────────────────────────────────────┐
 │ space ──► doe ──► study ──► data (Dataset)  │   │ mesh/dfg (O-grid + Delaunay, morphing)        │
 │             │        │          │           │   │   └► fem (P2 geometry, P2/P1 spaces, assembly)│
 │             │        │          ▼           │   │        └► ns (Stokes ─► steady ─► unsteady)   │
 │             │        │   reduction (POD, W) │   │             └► dfg (case, qoi, run drivers,   │
 │             │        │          ▼           │   │                  checkpoint, periodic stats)  │
 │             │        │   surrogates (GP,PCE,│   └──────────────────────────────────────────────┘
 │             │        │   field, validation) │                          ▲
 │             │        │          ▼           │            ┌─────────────┴──────────────┐
 │             │        │   sensitivity,       │◄───────────┤ ufe_uq.CylinderModel       │
 │             │        │   calibration        │ Model /    │ params dict -> DFGConfig   │
 │             ▼        ▼                      │ ModelResult│ RunResult -> ModelResult   │
 │          Model protocol (model.py)          │            │ + field_weights(name)      │
 └─────────────────────────────────────────────┘            └────────────────────────────┘
```

Direction of dependencies: `ufe_uq -> {ufe, uqkit}`; nothing else crosses (`tests/test_independence.py`).
Everything the UQ side knows about the solver passes through `ModelResult` and `field_weights`.

## Data contract between the packages

**Call.** `model(params: dict[str, float]) -> ModelResult(status, scalars, fields, info)`. The model is a
picklable dataclass (`CylinderModel(level, mode, base, fields, checkpoint_dir)`) so a process pool can ship
it to workers; the solver caches (meshes, spaces, factorisations) are rebuilt per worker process.

**Parameter mapping** (`ufe_uq.model.params_to_config`; physical values in, a `DFGConfig` out; unknown names
raise, which becomes `INVALID_INPUT`):

| parameter | mapping |
|---|---|
| `U_max`, `nu`, `inflow_asym`, `xc`, `yc`, `angle`, `dt`, `t_end` | copied to the config field of the same name |
| `Re` | `U_max = 1.5 Re nu / D` with `D = 0.1` (mutually exclusive with `U_max`), so `Re = Ū D / ν`, `Ū = 2 U_max / 3` |
| `radius`, `aspect` | semi-axes `a = r / sqrt(aspect)`, `b = r sqrt(aspect)` (area of a circle of radius `r` is kept; `r` defaults to 0.05, `aspect` to 1) |

Inflow asymmetry `α`: `u(y) = U_max 4 s (1-s) (1 + α (2s-1))`, `s = y/H`; the extra term integrates to zero,
so `Ū` and `Re` do not depend on `α`. Force coefficients always use the reference diameter `D = 0.1`, also
for a deformed obstacle, so coefficients of different samples are directly comparable.

**Run identity (hash).** `DFGConfig.hash()` = first 16 hex of the sha256 of the canonical JSON (sorted keys)
of the complete configuration (level, physics, geometry, mode, `dt`, `t_end`, solver options in `extra`).
It names unsteady checkpoints (atomic `.npz`, restart is bit-identical, tested). `uqkit.study.Study` keys
its cache by `config_hash({"model_id", "params"})` (sorted-key JSON, floats by `repr`), stores each result
atomically as `runs/<hash>.npz` + `.json` as soon as it finishes, and skips existing hashes on re-run, which
makes a study resumable and idempotent.

**Status.** `ufe.dfg.case.RunStatus` and `uqkit.model.Status` share the integer codes 0..5 (`OK`,
`DIVERGED`, `NOT_CONVERGED`, `INVALID_INPUT`, `TIMEOUT`, `ERROR`); the adapter maps by value. Non-finite
outputs from a run flagged OK become `DIVERGED` and the outputs are dropped. `Dataset` stores non-OK rows
with NaN outputs and a status vector; UQ routines mask them and report the count (e.g. `n_dropped` in
`SobolResult`). Invalid geometry (`MeshInvalidError`) is `INVALID_INPUT`; an exception in the model is
`ERROR` with the traceback in `info`.

**Scalars.** Steady: `C_D, C_L, dp, L_a, Re`. Unsteady: `C_D_max, C_D_mean, C_D_amp, C_L_max, C_L_amp,
C_L_rms, St, dp_half, dp_mean, t_periodic, shedding, Re` (`dp_half` = Δp half a period after the `C_L`
maximum, the Schäfer–Turek definition).

**Fields and weights.** Steady fields: `u_x, u_y, p, speed, vorticity`. Unsteady: `u_x_mean, u_y_mean, p_mean,
u_rms, p_rms, v_h1_amp, speed, vorticity`. Velocity-type fields (and `speed`) are nodal vectors on the P2
nodes, pressure-type fields and vorticity on the P1 vertices. All meshes of one level share one topology
(node `i` is the same material point for every geometry sample, see morphing below), so fields are compared
node by node. `field_weights(name)` returns the scalar FE mass matrix of the matching space (P2 or P1) assembled
on the reference geometry (circle of diameter 0.1) of the level, cached per process. The weighted inner
product `a^T W b` is the L² inner product on the reference geometry; for a morphed sample it approximates that
sample's own L² product (exact for fixed geometry), which is the accepted approximation of the field
surrogates. Vorticity `ω = ∂v/∂x − ∂u/∂y` is the L² projection of the P2 velocity gradients onto P1 on the
sample's own mesh.

## Numerical choices

Each choice answers one of the open questions of SPEC §7. Numbers are from `docs/verification/` (see
`docs/VERIFICATION.md`).

### Q1. Elements, time stepping, convection

**Taylor–Hood P2/P1, isoparametric P2 geometry.** P2/P1 on triangles is inf–sup stable without
stabilisation, gives third-order velocity in L² and second order in H¹ and second-order pressure
(measured: Stokes `u` 3.00/2.00, `p` 2.01), and its P2 edge midpoints give a natural curved-boundary
representation. Midpoints of obstacle edges are moved onto the exact curve (ellipse projector in
`ufe.mesh.dfg`), so the geometry map is P2 as well. Why this matters: with straight-sided P2 elements the
disk Poisson problem is limited to L² order 2 (measured 2.03, H¹ 1.50); isoparametric restores 3.04 / 2.04
(and the disk area converges at order 4 versus 2). Elements are therefore curved only on the obstacle;
the other boundaries are straight. Higher-order pairs (P3/P2) or discontinuous pressure were not needed:
the benchmark intervals are met with P2/P1 on the finest level and on the campaign level the accuracy is
characterised in `VERIFICATION.md`.

**Steady solver: Picard then Newton.** The nonlinear steady problem starts from the Stokes solution.
Picard (Oseen) iterations have a wide basin and linear convergence; once the relative residual drops below
`switch_tol` (1e-2) the solver switches to Newton with the exact Jacobian (the `N(w)` term of the assembly),
which converges quadratically (`tests/ufe/test_ns_steady.py::test_newton_quadratic_convergence`, observed
order above 1.6 on every step above round-off). The DFG 2D-1 case needs 5 Picard + 2 Newton iterations on level
0 and 4 + 3 on levels 1–2 (`docs/verification/dfg_2d1.md`). Backtracking guards Newton; non-finite or stalled
iterations return `converged=False` and become `NOT_CONVERGED` or `DIVERGED`, never a NaN solution flagged OK.
Optional viscosity continuation exists for harder cases. The Newton Jacobian is also what the linear
stability analysis (`ufe.ns.stability`) uses.

**Unsteady solver: BDF2, semi-implicit with extrapolated convection.** One linear Oseen-type solve per step:
`(3/(2dt) M + νA + C(u*)) u^{n+1} + Bᵀp^{n+1} = M(2u^n − u^{n−1}/2)/dt`, `B u^{n+1} = 0`, with
`u* = 2u^n − u^{n−1}`. Reasons: (i) second order in time at the cost of a single linear solve per step, no
inner nonlinear iteration (the Taylor–Green test shows temporal order → 2.01, `VERIFICATION.md`); (ii) the
convection matrix is the only part that changes between steps; (iii) the first step is BDF1, whose local
error O(dt²) does not reduce the global second order. Convective (non-skew) form with the do-nothing outflow.

**Time-step rule: `dt = 1/200 · min(1, 1.5 / U_max)`.** The default is `1/200` at `U_max = 1.5`
(Re = 100) and is shortened in proportion to `1.5/U_max` for faster inflows (`ufe.dfg.unsteady.default_dt`),
i.e. it keeps the advective CFL number roughly constant. The step is chosen for accuracy, not for stability:
the scheme ran stably at `dt = 0.01` on level 0 (no stability limit was probed), but the temporal error
shows in the shedding amplitude: on level 0 `C_L,max` is +3.4 % at `dt = 0.01` and −2.3 % at `dt = 0.005`
relative to the finest run (level 2, `dt = 1/400`), while `St` changes by 0.75 % and −0.22 %. The campaign
level uses `1/200`; halving to `1/400` on levels 1–2 changes `C_L,max` by −1.5 % and −1.5 %
(`VERIFICATION.md`). Divergence is still detected (velocity bound `10 U_max`, NaN) and returned as `DIVERGED`
with the time reached (tested).

**Linear algebra: GMRES with a reused LU.** The unsteady system matrix changes only through `C(u*)`.
GMRES (rtol 1e-8) is preconditioned by the sparse LU (SuperLU) of an earlier step's matrix. The LU is
refreshed on a fixed schedule (every 20 steps, plus at the BDF2 start) and whenever GMRES needs more than 6
iterations or fails. The fixed schedule is what makes a run restarted from a checkpoint bit-identical with an
uninterrupted one. Measured per-step CPU cost (`docs/verification/dfg_2d2.md`):

| level | fresh LU each step | GMRES, reused LU | factor |
|---|---|---|---|
| 0 (dt 0.01) | 0.194 s | 0.121 s | 1.6 |
| 1 (dt 0.005) | 1.055 s | 0.205 s | 5.1 |

No Python loops over elements: assembly is vectorised and summed into CSR through a precomputed pattern.

### Q2. Mesh generator and levels

**Generator (`ufe.mesh.dfg`, no external mesher).** The channel `[0, 2.2] × [0, 0.41]` is meshed in three
steps. (1) An **O-grid** around the obstacle: concentric rings (staggered by half a step) whose radii grow
geometrically so that layer thickness is about 0.87 of the tangential spacing, giving near-equilateral
triangles and boundary-layer resolution on the obstacle. (2) Free points in the rest of the channel are placed
by a DistMesh-type force equilibrium (Persson & Strang 2004) driven by a **size field** that is fine near
the ring and in the wake box `[0.2, 1.1] × [0.05, 0.36]`, and coarser upstream and downstream. (3) Everything
is triangulated by `scipy.spatial.Delaunay` and triangles inside the obstacle are removed. Boundary tags:
`inflow`, `outflow`, `wall`, `obstacle`. The generator is deterministic and cached.

**Levels** (reference circle; counts measured on the generated meshes; unknowns = 2·P2 velocity + P1 pressure):

| level | O-grid points | vertices | triangles | edge length min / median / max | unknowns |
|---|---|---|---|---|---|
| 0 (campaign) | 64 | 1499 | 2833 | 0.0049 / 0.0214 / 0.111 | 13161 |
| 1 | 112 | 4237 | 8212 | 0.0028 / 0.0117 / 0.061 | 37609 |
| 2 (verification) | 200 | 13293 | 26158 | 0.0015 / 0.0060 / 0.034 | 118781 |

Edge length scales as about 1/n_obs. Accuracy and cost per level are in `VERIFICATION.md`: steady level 0 solves in 2.9 s
(level 1 8.9 s, level 2 44.5 s) with all 2D-1 quantities inside the intervals at every level; for 2D-2 only
level 2 (both `dt`) is inside all four intervals, level 1 is inside at `dt = 0.005` and just misses `C_L,max`
at `1/400` (0.9898), and level 0 is the campaign level whose deviation is quantified there.

### Q3. Geometry variation with comparable fields

The obstacle is an ellipse (centre, semi-axes `a, b`, rotation). Every sample is **the same triangulation,
morphed**: the reference mesh vertex on the obstacle at polar angle φ moves to the point of the new ellipse
at parametric angle φ, and the displacement is extended into the domain by a **weighted P1 Laplace
extension** (stiffness of each element scaled by 1/area, so small near-obstacle elements move almost rigidly
and keep their shape; Stein, Tezduyar & Benney 2003), solved in 4 increments with zero displacement on the
other boundaries. Topology (connectivity, node count, element order) is therefore identical for all samples,
and node `i` of one field corresponds to node `i` of every other, with no interpolation noise. Mass-matrix
weights are taken on the reference geometry (see contract above).

**Validity box** (all combinations are valid on levels 0 and 1; tested by `test_box_corners_valid`): radius
0.035–0.065 (circle); `yc` 0.15–0.25; `xc = 0.2` (`xc` in [0.15, 0.3] accepted); aspect ratio `b/a` in
[0.5, 2] at fixed area `π 0.05²`; angle in [−π/4, π/4]. Outside, `MeshInvalidError` is raised when the wall gap
is below 0.04, the inflow gap below 0.05, a triangle inverts, or the minimum triangle quality (mean-ratio,
1 = equilateral) falls below 0.12; the adapter returns `INVALID_INPUT` and the study continues (recorded
rows, tested with a pool). Reason for the limits: morphing preserves topology but not element quality, so
the box is where quality stays acceptable on the campaign levels.

### Q9. Parallel throughput

Measured with `scripts/cost_scaling.py` (`docs/verification/cost.md`), 1 BLAS thread per process, Sobol design
over (Re, yc, radius, aspect, angle):

| level (steady) | serial median | best throughput | workers at best | speed-up |
|---|---|---|---|---|
| 0 | 2.49 s/run | 3.01 runs/s | 8 | 4.6 |
| 1 | 6.56 s/run | 0.43 runs/s | 8 | 3.1 |

Efficiency falls from 0.99 (2 workers) to 0.57 (8) and 0.29 (14): the sparse direct factorisation is
memory-bandwidth bound, so more than about 8 workers brings no gain (a shared machine also contributes).
At the best throughput a 24 h campaign would hold about 2.6·10⁵ level-0 or 3.7·10⁴ level-1 steady runs;
unsteady level-0 runs cost 26 s (cost.md, one run) to 136 s (`dfg_2d2.md`, `dt = 1/200`, includes the
spin-up to the periodic state), so realistic periodic studies are of order 10²–10³ runs
(see STUDY_UNSTEADY.md).

### Forces: volume form versus boundary integral

Forces are evaluated in **volume (residual) form**: the test function is the unit vector on all P2 dofs of
the obstacle boundary (zero elsewhere), and the weak momentum residual of that test function equals minus the
force on the obstacle (John 2004; Braack & Richter 2006). For the discrete solution it is exact and avoids
evaluating stresses on a curved boundary, and it includes the inertia term in the unsteady case. Measured
difference with the boundary integral (`docs/verification/dfg_2d1.md`) on `C_D`: level 0 5.57914 vs 5.57675,
level 1 5.57885 vs 5.57824, level 2 5.57952 vs 5.57941. Against Nabh's 5.57954 the relative error of the
volume form is 7·10⁻⁵ / 1.2·10⁻⁴ / 2·10⁻⁶, of the boundary integral 5.0·10⁻⁴ / 2.3·10⁻⁴ / 2.3·10⁻⁵; `C_L`
agrees between the two to four digits. The boundary integral is kept for comparison only.

### Phase-independent outputs for the periodic regime

A small parameter change shifts the vortex phase at any fixed time, so instantaneous fields are hard to
learn (SPEC §6.1). The unsteady driver detects the periodic state on `C_L` (peaks refined by parabolas;
`n_cyc = 4` successive periods and peaks within 1e-3) and accumulates statistics **on the fly over `K = 4`
whole periods** after it: scalars `C_D,mean, C_D,max, C_L,max, C_L,rms`, amplitudes, `St = D f / Ū` from the
mean period, `Δp` at half a period after the `C_L` maximum; fields `u_x_mean, u_y_mean, p_mean`, RMS
fluctuations `u_rms, p_rms`, and the first-harmonic amplitude of `v`, `v_h1_amp = 2|Σ v_j e^{−iωt_j}|/n`
over the window. Time statistics over whole periods and harmonic amplitudes do not depend on the phase, are
smooth functions of the parameters inside the shedding regime, and need no phase alignment or
interpolation; the harmonic phase (which is what carries the shift) is deliberately not exported. Snapshots
are not used as learning targets. What the surrogates can learn from them: (see STUDY_UNSTEADY.md).

### Q4–Q8: outputs of the G4 studies

| question | where decided |
|---|---|
| Q4 shedding onset across the box and how the regimes are handled | Linear stability (`ufe.ns.stability`, ARPACK shift-invert on the Newton Jacobian): Re_c = 48.98 (level 0) / 48.99 (level 1) for the reference geometry, St_c = 0.268, confirmed by unsteady runs (Re 44 decays, 52/58 saturate; amplitude fit gives 48.7). Over the 5-D geometry/inflow box Re_c ranges 36.6–76.3 (aspect ratio dominates, then radius). Regimes are kept apart: steady study Re ≤ 38 (0 of 4·10⁵ MC draws of its box above Re_c, margin ≈ 6 Re units); periodic study Re ≥ 100 recommended (1.25 × max Re_c). See ONSET.md. |
| Q5 run length for converged statistics | Run from the Stokes start until cycle detection on C_L reports a periodic state (period/amplitude change < 1e-3 over 4 cycles; t ≈ 4–5 at Re 100), then measure K = 4 periods. K = 4 vs K = 8 differ by < 4e-4 (scalars) and < 5e-3 (fields) on box corners; runs to t = 30 confirm the limit cycle. Level-0 cost 110–140 s idle (≈ 310 s under load). See STUDY_UNSTEADY.md. |
| Q6 output representations of the periodic regime that surrogates learn | Phase-independent ones: St, mean/amplitude/RMS of forces, time-mean and RMS fields, first-harmonic amplitude (test Q² ≥ 0.999). Instantaneous quantities at a fixed time are not learnable (Q² ≈ 0 for C_L(t*) and v'(t*); the phase spreads over ~28 cycles across the box). See STUDY_UNSTEADY.md. |
| Q7 which surrogate for which output, runs needed | GP (Matérn 5/2 ARD) is the default for scalars and POD modes; PCE is equally good in the steady regime; quadratic regression saturates (Q² 0.985–0.9995). Steady: n = 128–256 gives Q² > 0.9999. Periodic: n = 128 gives test Q² ≥ 0.9994 (C_D_amp hardest). |
| Q8 observables that make the calibration identifiable | Dimensionless outputs only constrain Re, so C_D alone leaves U_max/ν degenerate; dimensional Δp (∝ U²) breaks it (steady study). Periodic: St + C_D_mean + C_L_amp + dp_mean identify Re (±0.4 %) and radius (±0.4 %); inflow asymmetry is not identified. A discretisation-bias term (level 0 → level 1, +0.6 to +5.3 %) is required for correct posteriors. |

For the steady regime the answers to Q7 and Q8 are in `docs/STUDY_STEADY.md` (n = 128–256 gives Q² > 0.9999
for every scalar and field; C_D alone does not identify `U_max` and `ν` separately, adding Δp and L_a does).

## uqkit design

**Array-level APIs.** Surrogates, sensitivity and calibration take plain numpy arrays (`X (n, d)`, `y (n,)`
or `(n, m)`); nothing in them knows about the solver, a `Study`, or a file format. `fit(X, y) -> self`,
`predict(X, return_std=False)`. This is what keeps the library solver-independent and testable on analytic
functions before any solver data exists.

**Canonical unit cube.** `ParameterSpace` holds named `Parameter`s with a marginal distribution (uniform,
normal, truncated normal, log-uniform, lognormal, beta, Dirac) and a role (uncertain / design / calibrated /
fixed). `to_unit` / `from_unit` map to and from `[0, 1]^d` through the marginal CDFs (independent marginals),
so designs, GP input scaling and calibration priors are defined once on the cube, and log-uniform inputs
(`U_max`, `ν` in the steady study) are handled by their own CDF. Fixed parameters are Diracs and are overridden
by their value.

**Designs.** Monte Carlo, Latin hypercube (maximin by random restarts), scrambled Sobol' sequence
(`scipy.stats.qmc`, with a balance warning for `n` not a power of two), Saltelli design (`A`, `B`, `AB_i` from
one 2d-dimensional Sobol' sequence; `n (d + 2)` runs; `stack` / `unstack` keep the order straight) and Morris
trajectories with spread-maximising selection. All are deterministic given `seed`.

**Study.** Resumable on-disk cache keyed by the run hash, atomic writes, local `ProcessPoolExecutor`
(forkserver/spawn) with single-threaded BLAS in the workers, per-run timeout via `SIGALRM`, exceptions
recorded as `ERROR` rows.

**Weighted POD.** For snapshots `F (n, m)` and a symmetric positive definite weight `W` (the FE mass
matrix), the modes minimise the mean squared `W`-norm reconstruction error and are `W`-orthonormal
(`Φᵀ W Φ = I`), computed by the method of snapshots (eigen-decomposition of the `n × n` matrix `F_c W F_cᵀ`).
The mass matrix matters because nodal values on a graded mesh are not equally important: the Euclidean POD
would weight the dense wake and obstacle region far more than the physically relevant L² norm does. Tests
show the reconstruction error equals the sum of the discarded eigenvalues and that the weighted POD equals the
Euclidean POD of the transformed snapshots `L^T F`.

**Surrogates.** *Gaussian process*: anisotropic (ARD) Matérn-5/2 or squared-exponential kernel, constant
(or linear) mean treated by generalised least squares (**universal kriging**, so the predictive variance
includes the mean-coefficient uncertainty), variance profiled out, hyperparameters (log length-scales, nugget
ratio) by L-BFGS-B on the concentrated log marginal likelihood with analytic gradients and multi-start, inputs
scaled to the unit box and outputs standardised. **Closed-form leave-one-out** (Dubrule 1983) gives
cross-validation residuals and variances without refitting; it equals brute-force LOO at fixed
hyperparameters (tested). *PCE*: orthonormal Legendre/Hermite bases, total-degree (optionally hyperbolic)
truncation, least squares with closed-form LOO error for degree selection, sparse orthogonal matching
pursuit, Sobol' indices read from the coefficients. *Field surrogate*: weighted POD followed by one scalar
regressor per retained coefficient; the pointwise standard deviation assumes independent coefficient errors
and excludes the truncation error. Validation: Q², RMSE, coverage of predictive intervals, k-fold CV (scalar
and mass-weighted field), learning curves, and baselines (mean, linear, quadratic least squares).

**Sensitivity.** Sobol' first-order (Saltelli 2010) and total-order (Jansen 1999) estimators with percentile
bootstrap confidence intervals, vector outputs (per-node Sobol' maps) in one call, rows with NaN dropped and
counted; Morris elementary effects (`μ*`, `σ`).

**Calibration.** Gaussian likelihood whose covariance is `Σ(θ) = Σ_noise + Σ_surrogate(θ)` (the predictive
variance of the surrogate is added, so an uncertain surrogate widens the posterior instead of being trusted).
In the studies a discretisation term is added on top: the mean and variance of the level difference
between the campaign level (surrogate training) and a finer level (the synthetic truth), estimated from paired
runs. Engines: Laplace (multi-start bounded MAP, finite-difference Hessian), adaptive Metropolis (Haario
2001), affine-invariant ensemble sampler (Goodman & Weare 2010), tempered SMC with adaptive tempering and MH
rejuvenation (Del Moral 2006, also returns the evidence); diagnostics split-R̂, ESS, MCSE; empirical coverage
of central credible intervals over repeated synthetic truths. Synthetic data come from a finer mesh level
than the surrogate's training level (no inverse crime).

## Future work

`docs/plans/WP5-workbench-gui.md` is a draft plan for a GUI workbench on top of these packages; it is not
implemented and GUIs are out of scope of the present brief. Stretch goals not built: robust optimisation,
multi-fidelity estimation.
