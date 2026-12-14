# End-to-end UQ study, steady regime (G3)

Driver: `scripts/study_steady.py` (resumable; `uv run python scripts/study_steady.py --workers 8`).
Solver runs are cached in `runs/study_steady/` (git-ignored), figures in `docs/figures/steady/`,
all tables in `docs/results/steady/tables.md` (the tables below are excerpts), numbers in
`docs/results/steady/summary.json`. Smoke test: `tests/integration/test_study_steady_smoke.py`.

## 1. Solver bug found (needs a fix in `ufe`, worked around here)

`ufe.dfg.steady._setup` caches the `SteadyNS` problem (including the Dirichlet data) under the key
`(level, xc, yc, a, b, angle, inflow_asym)`, which omits `U_max`. Two runs in the same process with
the same geometry/asymmetry but different `U_max` silently return the result of the first `U_max`
with status OK (reproduced: `U_max` 0.2 then 0.3 gives C_D = 3.119 instead of 5.579). Random-geometry
designs never hit the cache, but Saltelli, Morris and one-at-a-time designs do. In this study the
first campaign had 4 of 448 corrupted Saltelli rows and 7 of 120 Morris rows (Sobol index of nu came
out 0.97 instead of 0.26 before detection). Workaround: `SafeCylinder` calls
`ufe.dfg.steady.clear_cache()` before every run (no extra cost where the cache never hits); the
affected campaigns were rerun (`-safe` model ids). Training, test and level-1/2 sets were not affected
(distinct geometries). Suggested fix: add `U_max` (and `nu`) to the key.

## 2. Setup

| parameter | distribution | Re effect |
|---|---|---|
| U_max | LogUniform(0.2, 0.4) | Re = (2/3) U_max D / nu, D = 0.1 |
| nu | LogUniform(0.7e-3, 1.4e-3) | equal log-width ln 2, so Re in [9.5, 38] |
| inflow_asym | U(-0.2, 0.2) | none (flux preserving) |
| radius | U(0.04, 0.06) | blockage |
| yc | U(0.18, 0.22) | symmetry breaking |

Steady regime: the highest-Re samples of the whole box were rerun with `run_unsteady` (perturbed start,
level 0, Re = 37.1 and 37.0): both returned `shedding = 0` (flow stayed steady, C_L_amp = 0), 47-58 s each.
All steady solves (about 1,550 level-0, 56 level-1, 17 level-2) converged (0 failed, see accounting below). Outputs: C_D, C_L, dp, L_a and fields
u_x, u_y, p, vorticity (FE-mass weighted, level 0 = campaign level).

Costs (8 workers, machine shared): level 0 median 2.4-3.1 s per run (about 2.3 runs/s), level 1 about 16 s,
level 2 about 107 s (under load; 45-56 s serial). Designs: training = scrambled Sobol (nested prefixes, n up
to 512), independent test = LHS 256, solver Saltelli n = 64 (448 runs), Morris r = 20 (120 runs), 8 triples
for the Re-collapse (24), 16 L0/L2 and 32 L0/L1 pairs, 24 level-1 truths, 1 level-2 truth.

Run accounting: 0 failed runs in every campaign (table in `tables.md`); total level-0 CPU about 4,200 s,
level-1 about 860 s, level-2 about 1,770 s. Whole script about 45 min wall in a shared machine.

## 3. Surrogates

Inputs are the unit-cube coordinates of the marginal CDFs (log scale for U_max, nu). GP = Matern 5/2 ARD,
constant mean, jitter-only nugget; PCE = Legendre, degree chosen by LOO (max 10); baselines = quadratic
least squares, mean. Test set = 256 independent LHS runs; CV = 10-fold on 512 runs.

| output | model | CV Q2 | test Q2 | test RMSE | test cov68 / cov95 |
|---|---|---|---|---|---|
| C_D (sd 1.2) | GP | 0.999999 | 1.000000 | 5.4e-4 | 0.98 / 1.00 |
| C_D | PCE | 1.000000 | 1.000000 | 4.6e-5 | 0.93 / 0.98 |
| C_D | Quad | 0.99938 | 0.99950 | 2.7e-2 | 0.85 / 0.96 |
| C_L (sd 0.12) | GP | 0.99993 | 0.999993 | 3.2e-4 | 0.96 / 1.00 |
| C_L | PCE | 0.99998 | 0.999999 | 1.2e-4 | 0.93 / 0.99 |
| C_L | Quad | 0.974 | 0.985 | 1.5e-2 | 0.89 / 0.97 |
| dp (sd 0.040) | GP | 0.999999 | 1.000000 | 1.6e-5 | 0.95 / 0.99 |
| dp | PCE | 1.000000 | 1.000000 | 7.4e-7 | 0.92 / 0.98 |
| dp | Quad | 0.99943 | 0.99945 | 9.3e-4 | 0.74 / 0.95 |
| L_a (sd 0.035) | GP | 0.999998 | 0.999999 | 4.2e-5 | 0.73 / 0.95 |
| L_a | PCE | 0.999998 | 0.999999 | 3.3e-5 | 0.77 / 0.96 |
| L_a | Quad | 0.99970 | 0.99975 | 5.4e-4 | 0.80 / 0.95 |

(Mean predictor: Q2 about 0. Full table incl. CV RMSE in `tables.md`.) Figures: `parity_scalars.png`,
`learning_curves_scalars.png`.

Learning curves (test Q2, n = 16, 32, 64, 128, 256, 512): GP C_D 0.9953, 0.99927, 0.99997, 0.99999, 1, 1;
C_L (the hardest, it is odd in the asymmetry and small) 0.72, 0.967, 0.9961, 0.99977, 0.99996, 0.99999.
PCE overtakes GP above n = 256 (the outputs are close to polynomial); the quadratic baseline saturates
at Q2 0.9995 (C_D) and 0.985 (C_L), i.e. it cannot capture the Re-nonlinearity and the asymmetry-yc
interaction. Fitting log y improves the small-n GP for the positive outputs. **No output is unlearnable**
in this box: the response is smooth (Re <= 38, no shedding), so n = 128-256 already gives Q2 > 0.9999;
n = 256 was taken as the production size (sensitivity, calibration), 512 for the final scores.

Field surrogates (weighted POD with the FE mass matrix + one GP per mode; modes retained = residual
energy 1e-7, capped at 40): test Q2 in the mass norm 1.00000 (u_x), 0.99999 (u_y), 1.00000 (p), 0.99999
(vorticity) at n = 256; 5-fold CV 0.999996, 0.99998, 0.99999, 0.99997. POD energy: 99 % needs 3-5 modes,
99.99 % needs 7-16, 99.999 % needs 13-22 (`pod_energy.png`, `pod_modes.png`). Pointwise coverage of
the predictive intervals on the test set: 68 % -> 0.89-0.91, 95 % -> 0.97-0.99 (conservative; the field
std excludes the truncation error but is dominated by the GP). Field learning curves
(`learning_curves_fields.png`): Q2_W 0.986-0.996 at n = 16, 0.9997 at n = 64, 0.99999 at n = 256.

## 4. Sensitivity

Sobol first/total indices (95 % bootstrap CI) from the GP surrogate (Saltelli, 16384 x 7 evaluations)
and from the solver (n = 64 x 7); PCE analytic indices agree with the GP to 3 digits (`tables.md`).
Figure `sobol_bars.png`; Morris on the solver in `morris.png`.

| output | U_max S/ST | nu | inflow_asym | radius | yc |
|---|---|---|---|---|---|
| C_D | 0.278 / 0.292 | 0.278 / 0.292 | 0.000 / 0.001 | 0.424 / 0.434 | 0.000 / 0.001 |
| C_L | 0.010 / 0.080 | 0.010 / 0.080 | 0.647 / 0.665 | 0.008 / 0.070 | 0.142 / 0.303 |
| dp | 0.950 / 0.954 | 0.024 / 0.025 | 0.000 / 0.001 | 0.022 / 0.024 | 0.000 / 0.001 |
| L_a | 0.437 / 0.451 | 0.437 / 0.451 | 0.000 / 0.000 | 0.104 / 0.114 | 0.003 / 0.003 |

The solver estimates (n = 64) agree with the surrogate in every cell (all surrogate values inside the solver
CI) but their first-order CIs are wide (the Saltelli first-order estimator is noisy at n = 64; total indices
are tighter, e.g. C_D ST: U_max 0.324 [0.20, 0.46], nu 0.276 [0.18, 0.42], radius 0.424 [0.26, 0.65]).
Morris mu*/sigma (unit coordinates) ranks C_D: radius 2.8 > U_max 2.35 = nu 2.33 >> asym, yc; C_L: asym 0.33
> yc 0.22 > U_max, nu, radius; dp: U_max 0.13 >> others; consistent with Sobol.

Per-node Sobol maps (POD+GP, n = 512 Saltelli): for |u| the variance-weighted aggregate is 0.94 U_max
(trivial amplitude scaling); for |u|/U_mean (`sobol_map_speed_normalised.png`) U_max and nu each 0.18, radius
0.11 (near-obstacle, wake), asymmetry 0.10 (inflow region), yc 0.40 (the shear layers, where a vertical
shift moves the wake). The maps localise what the scalar indices average out.

**Dimensional analysis (SPEC section 5).** (a) Direct: for 8 random base points, runs with (U_max, nu) and
(0.6 U_max, 0.6 nu), (1.4 U_max, 1.4 nu) (same Re): C_D, C_L, L_a agree to a maximum relative difference of
4e-15 (absolute 3e-14), i.e. rounding; dp differs by up to a factor 4.5 across a triple but dp/U_mean^2 agrees
to 9e-16 (`dimensional_check.png`). (b) Sobol: for C_D and L_a the indices of U_max and nu are identical within
CI (0.278 vs 0.278, 0.437 vs 0.437; surrogate CIs overlap completely; the equality is exact for equal
log-widths), as is dp/U_mean^2 (0.351 / 0.351). The dimensional dp is dominated by U_max (0.95 vs 0.024)
because dp = rho U_mean^2 f(Re, geometry) is quadratic in the amplitude while its Re-dependence is weak
(f varies 2.6-3.6 over the box): variation of U_max at fixed nu changes dp mostly through U^2.

## 5. Calibration (no inverse crime)

Truth theta* = (U_max 0.30, nu 1e-3, radius 0.0525, asym 0.08; yc = 0.2 known), Re = 20. Data: level 2
(118,781 dofs) C_D, dp, L_a, C_L plus Gaussian noise (sd = 2 % of the prior sd of each observable: 0.024,
8e-4, 7e-4, 2.6e-3, i.e. about 0.4 % of C_D). Forward model: multi-output level-0 GP (n = 256). Likelihood
covariance = noise + GP predictive variance + level-0 discretisation-discrepancy variance, mean shifted by
the mean discrepancy, both estimated from 16 paired L0/L2 runs (mean(L2-L0): C_D 4.3e-4, dp 3.2e-5, L_a
3.3e-5, C_L 9.8e-5; sd comparable). Priors uniform on the study box (sampled in unit coordinates).

Identifiability (SMC, posterior mean +- sd; `posteriors_identifiability.png`):

| observables | U_max | nu x 1e3 | radius | asym | Re |
|---|---|---|---|---|---|
| C_D | 0.285 +- 0.054 | 1.009 +- 0.18 | 0.0507 +- 0.005 | 0.00 +- 0.12 | 19.2 +- 4.1 |
| C_D + dp | 0.2987 +- 0.0022 | 1.023 +- 0.19 | 0.0519 +- 0.0045 | prior | 20.2 +- 4.0 |
| C_D + dp + L_a | 0.2997 +- 0.0011 | 0.9924 +- 0.005 | 0.05241 +- 0.0002 | prior | 20.13 +- 0.09 |
| + C_L (all four) | 0.2998 +- 0.0010 | 0.9922 +- 0.005 | 0.05249 +- 0.00016 | 0.0791 +- 0.0029 | 20.15 +- 0.09 |

C_D alone constrains a combination (essentially Re modulo radius), leaving U_max and nu individually
free (ridge in the (U_max, nu) plane); adding dp pins U_max (dp scales with U^2) and thereby nu through Re
only weakly (ridge persists until L_a, which depends on Re and radius, resolves radius and nu); asymmetry is
identified only by C_L. With all four observables every parameter is recovered within about 1.5 sd (nu is
1.4 sd low: it sits 0.8 % below the truth, a residual discretisation/surrogate effect).
Engines agree (Laplace, adaptive Metropolis 4 x 3000 draws, SMC 2000 particles); AM split R-hat <= 1.008,
ESS 690-1100, acceptance 0.28-0.33 (`posterior_engines.png`, `am_traces.png`).

Ablation on the same truth (`tables.md`): removing the bias term or the surrogate variance shifts the
posterior mean by <= 0.4 sd at 2 % noise and changes the widths only for inflow_asym (3.6 % -> 3.4 %
without surrogate variance, 0.9 % -> 0.2 % at 0.05 % noise). At this noise the discretisation bias
(about 0.002 of the C_D noise sd) is negligible; it matters only at the high-precision end.

**Coverage over 24 level-1 truths** (truths drawn by LHS from the prior; level-1 data; bias term from 32 L0/L1
pairs; ensemble sampler; mean over the 4 parameters; standard error about 0.04):

| noise (% of prior sd) | variant | 50 % | 80 % | 95 % |
|---|---|---|---|---|
| 2 | bias + surrogate var | 0.41 | 0.74 | 0.96 |
| 2 | no bias term | 0.40 | 0.76 | 0.96 |
| 0.5 | bias + surrogate var | 0.47 | 0.84 | 0.95 |
| 0.5 | no surrogate var | 0.44 | 0.71 | 0.92 |
| 0.05 | bias + surrogate var | 0.83 | 0.97 | 0.99 |
| 0.05 | no bias term | 0.75 | 0.94 | 0.99 |
| 0.05 | bias, no surrogate var | 0.35 | 0.62 | 0.80 |

At realistic noise the intervals are calibrated (0.95-0.96 at the 95 % level; mild under-coverage of
nu and radius at 50 %: 0.33-0.38). In the high-precision regime the posterior is narrower than the surrogate
error: omitting the surrogate variance collapses coverage (95 % -> 0.80, inflow_asym 0.42), and the
discretisation-bias term moves 50 % coverage from 0.75 to 0.83 (the model with both terms is conservative).

## 6. Conclusions and limitations

* In this steady box every scalar and field is learned to Q2 > 0.9999 with 256 runs; PCE is the most
  accurate for the smooth scalars, GP gives usable predictive std; a quadratic model is insufficient.
* Sensitivity: C_D and L_a depend on U_max and nu only through Re (verified to rounding) with equal indices;
  radius is the main geometric driver; C_L is governed by inflow asymmetry and yc; dimensional dp by U_max.
* Calibration needs dp (or L_a) beyond C_D to separate U_max and nu; the surrogate-variance term is
  essential when the noise is below the surrogate error; the bias term matters only for very precise data
  because the level-0 discretisation error here is small (C_D 1e-4 relative).
* Limitations: yc assumed known in calibration; synthetic Gaussian noise; coverage from 24 truths
  (SE 0.04); unsteady check only on two samples at level 0 and t <= 50; the first-order solver Sobol CIs
  (n = 64) are wide; the surrogate-based Sobol CIs reflect Monte Carlo error only, not surrogate error;
  the discretisation discrepancy is modelled as a constant mean plus independent variance (it varies with the
  parameters); field GP intervals exclude POD truncation.
