# Onset of vortex shedding (Hopf bifurcation) across the parameter box

Code: `src/ufe/ns/stability.py`, `scripts/onset.py`, `tests/ufe/test_stability.py`.
Data: `docs/results/onset/` (`onset.json` is the machine-readable summary read by the periodic study;
`map_level0.jsonl`, `map_level1.jsonl`, `validate.jsonl`, `steady_box_overlap.json`).
Figures: `docs/figures/onset/` (`cuts.png`, `scatter.png`, `validation.png`).

## Method

Linear stability of the steady solution `(U, P)`: perturbations `exp(lambda t) q` satisfy
`J q = lambda M q`, `J = -K` with `K` the exact Newton Jacobian (Oseen + Newton term, pressure and
continuity blocks, Dirichlet dofs eliminated) and `M = blockdiag(Mu, Mu, 0)` the P2 velocity mass
matrix. `M` is singular, so there are infinite eigenvalues; ARPACK shift-invert
(`scipy.sparse.linalg.eigs`, sigma = i*2*pi*St/D_ref, St in {0.18, 0.25, 0.32}, k = 2 per shift) maps
them to zero and returns the eigenvalues nearest the shifts, which are merged and sorted by real
part. A sign slip (`lambda M q = -K q`) is the classical pitfall; it is fixed and tested.
`Re_c` is the root of `Re -> max Re(lambda)` (Brent, xtol 0.05) on a bracket, tracking the
oscillatory branch with a single shift at the previous eigenvalue. The Reynolds number is varied
through `nu` at fixed inflow (`U_max = 1.5`, mean speed 1), so mesh, BC data and Newton start values
are reused. `Re = U_mean D_ref / nu`, D_ref = 0.1 (DFG convention, `DFGConfig.Re`). `St_c = Im(lambda)
D_ref / (2 pi U_mean)`. Geometry parametrisation as in `ufe_uq`: a = r/sqrt(aspect), b = r sqrt(aspect).

## Reference geometry

| level | Re_c | St_c |
|---|---|---|
| 0 | 48.98 | 0.2677 |
| 1 | 48.99 | 0.2682 |

Level 1 vs level 0 on 8 points (centre, corner00, corner31, radius/yc extremes, aspect 0.7):
differences -0.7 % ... +0.1 % (largest: corner00, 66.57 vs 67.03). The discretisation sensitivity of
Re_c is below 1 %; level 0 is adequate for the map.

Literature context: unconfined circular cylinder Re_c ~ 46-47 (Jackson 1987; Barkley & Henderson 1996,
Re on D and free-stream speed; Williamson 1996 reviews ~47). Our value 48.98 (Re on the mean
channel inflow, blockage 0.24, off-centre cylinder) is in the expected neighbourhood; confinement is
known to shift Re_c (Sahin & Owens 2004) but a quantitative comparison with confined values was not
made here. Unconfined Re_c was not re-derived (the domain is the DFG channel only).

## Validation against unsteady runs (level 0, `perturb = 0.02`, run_unsteady)

| Re | linear sigma | unsteady (envelope decay / saturated amplitude) | St linear | St unsteady |
|---|---|---|---|---|
| 44 | -0.473 | decay -0.41 (peaks, t in 6-40, above noise floor) | 0.266 | 0.257 |
| 48 | -0.087 | decay -0.036 (slow, still decaying at t = 40) | 0.267 | 0.267 |
| 52 | +0.256 | saturates, amplitude of C_L - C_L,steady = 0.234 | 0.269 | 0.272 |
| 58 | +0.704 | saturates, amplitude 0.393 | 0.271 | 0.278 |

(Re = 66 was not completed.) The perturbation bump produces a large transient (C_L deviation 0.35), so
supercritical runs saturate before a clean linear growth stage exists and an envelope growth rate
cannot be fitted there. Instead the saturated amplitudes follow the Hopf normal form
A^2 = a (Re - Re_c): fitting Re = 52 and 58 gives Re_c = 48.7 (unsteady) against 48.98 (linear); two
points only, so this is a consistency check, not an independent determination. Subcritical decay
rates agree in sign and order of magnitude with the linear growth rates (-0.41 vs -0.47; -0.036 vs
-0.087); the Re = 48 mismatch is nonlinear/finite-time (decay is very slow near onset and the
fit window is contaminated by the long transient). The frequency agrees within 1-4 %. Onset is
therefore confirmed to within about 1 Re unit; no unsteady run showed shedding below Re_c.
Run-time note: the unsteady validation runs took 550-1500 s each on the heavily loaded machine
(about 110-140 s unloaded for a level-0 2D-2 run from rest); this validation stage is the main
limitation (only 4 of the 5 planned points finished; see Limitations).

## Cost of a stability computation

Level 0 (12.5k free dofs): steady Newton solve (warm) 1.4-2.7 s, one shift-invert eigensolve
0.4-1.1 s with k = 2 on an unloaded core (6-23 s per full `analyse` when the machine had load 15-30). A
full Re_c search (about 10 steady+eigen evaluations) took 61 s at level 0 and 431 s at level 1
under load; the mean over the 83-point map was 88 s per Re_c with 2-3 concurrent processes. One
stability analysis is 1-2 orders of magnitude cheaper than one unsteady run; a complete Re_c is
comparable to or cheaper than a single unsteady run and, unlike it, gives Re_c directly. Memory: 1-2.7
GB per worker at level 0 (SuperLU of the shifted system; worker processes must be recycled).
Note k = 4 or 6 per shift was found to converge much more slowly than k = 2 (conjugate pair).

## Map over the box (level 0, 83 points)

Design: centre, all 32 corners, 30 LHS points (seed 7), and 1-D cuts (5 parameters x 4 values). All
83 converged (`status ok`, none failed).

| quantity | Re on D_ref = 0.1 | Re on actual cross-stream extent |
|---|---|---|
| min over box | 36.6 (lhs23, corner19) | 37.9 |
| centre | 48.98 | 48.98 |
| max over box | 76.3 (lhs07) | 70.0 |

St_c ranges 0.247-0.320 (median 0.271). A linear fit in the unit cube (rms residual 3.3 on D_ref)
gives Re_c ~ 50.7 - 13.0 aspect* - 3.1 radius* - 0.7 yc* + 0.6 asym* (starred variables scaled to
[-1, 1]); the aspect ratio dominates (taller obstacle = larger y-extent = earlier shedding), then
radius; yc, inflow_asym and angle have effects below 1 Re unit individually (angle ~ 0.1). With the actual
extent as length scale the radius effect changes sign (bigger obstacle, larger Re_D at the same Re) and the
spread shrinks to 37.9-70.0. 1-D cuts: `cuts.png`; scatter: `scatter.png`.

## Recommendations

* Periodic-shedding study: use Re (D_ref convention) >= 100. The maximum Re_c over the box is 76.3; a
  25 % margin gives 95.4, rounded up to 100 (`recommended_min_Re_for_periodic_study` in `onset.json`).
  This also keeps the near-critical slow-growth regime (the saturation takes hundreds of time units
  as sigma -> 0) out of the box. With a box that fixes aspect = 1 and angle = 0, the maximum
  Re_c is about 55, so Re >= 70 would suffice there.
* Steady study: use Re <= 30 for the whole 5-parameter box (0.9 x min Re_c, rounded down;
  `recommended_max_Re_for_steady_study`). For aspect = 1, angle = 0 the lowest Re_c is about 44.3 (see below).

## Overlap of the committed steady study with the unstable regime

The steady study (U_max LogU(0.2, 0.4), nu LogU(0.7e-3, 1.4e-3), inflow_asym U(-0.2, 0.2),
radius U(0.04, 0.06), yc U(0.18, 0.22); Re = 2 U_max D_ref / (3 nu) in 9.5-38.0) does not vary aspect
or angle. Method: a quadratic response surface in the five geometry/inflow parameters (21 coefficients) fitted
by least squares to the 83 level-0 Re_c values (leave-one-out rms 2.2 Re units, max 6.9; fit rms
1.6), evaluated at aspect = 1, angle = 0 for 4e5 Monte-Carlo draws of the steady-study distributions
(`steady_box_overlap.json`). Re_c(radius, yc, asym) on this slice ranges 44.3-55.2; the lowest corner is
radius = 0.06, yc = 0.22, inflow_asym = +0.2 (44.3), followed by radius 0.06, yc 0.18, asym -0.2 (44.7); the highest
is radius 0.04, yc 0.18, asym +0.2 (55.2). The fraction of the steady box with Re > Re_c(geometry) is
0.0 (0 of 400,000, upper 95 % bound ~ 1e-5); only 0.17 % of the draws exceed 36.6, the global minimum over the 5-D box,
and 0 exceed 40. The largest Re in the box (38.0) is below the lowest Re_c on the slice
(44.3) by 6.3 units (14 %), which exceeds twice the surrogate LOO rms (4.4 units). Implication: all steady-study
samples lie on the stable steady branch, so the steady solutions are physical attractors (the
flow converges to them from rest) and the steady QoIs are legitimate; the closest samples (Re 36-38 with
a large radius and small nu) still have a margin of >= 6 Re units in Re_c, but have slow modal decay
(sigma ~ -1 near Re = 38 for the reference geometry, vs -4.7 at Re = 20; interpolated, not computed there), which matters if a time-marching to steady state is used. An
extension of the steady box to aspect != 1 would cross the onset (Re_c down to 36.6 at aspect 1.4).

## Limitations

* Level 1 was checked at 8 of 83 points only (<= 0.7 % difference); the rest of the map is level 0.
* Unsteady confirmation is limited to Re = 44, 48, 52, 58 at the reference geometry (Re = 66 and
  the planned level-1 unsteady comparison were stopped for CPU/memory reasons; envelope growth
  rates could not be fitted for supercritical runs because of the large initial transient).
* The Re_c values are tracked along one eigenvalue branch; a different (e.g. real) leading mode at
  extreme geometries would be missed, though the bracket test `sigma(lo) < 0 < sigma(hi)` held at all
  83 points.
* Only the Hopf point is computed, not the post-critical limit cycle amplitude beyond a 2-point check.
* The overlap fraction is based on a quadratic surrogate (LOO rms 2.2); it does not change the conclusion
  (0 %), given a 6-unit margin.
