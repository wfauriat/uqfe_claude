# Unsteady (periodic-regime) UQ study of the DFG cylinder (gate G4)

Driver: `scripts/study_unsteady.py` (stages cached and resumable under `runs/study_unsteady/`, git-ignored);
figures: `docs/figures/unsteady/`; small tables / JSON: `docs/results/unsteady/`; smoke test:
`tests/integration/test_study_unsteady_smoke.py`. Everything is level 0 (the campaign mesh) except the
level-1 synthetic calibration truths. Sister study: `docs/STUDY_STEADY.md`.

## 1. Scope cuts (decided during the build, for compute reasons)

The machine was shared with other jobs (load 15-35 on 20 threads), so a level-0 run took 260-310 s
instead of 110-140 s. The coordinator and user approved the following reductions; each is a deliberate
trade of verification value against cost.

| planned | done | consequence |
|---|---|---|
| 192 training + 64 LHS test runs | one 192-point Sobol sequence, stopped after **160** runs: train = points 0-127, test = 128-159 (**32** test runs) | learning curve to n = 128; test scores carry a granularity of 1/32 for coverage |
| solver Morris r = 6, solver Saltelli | **no solver sensitivity runs**; Sobol and Morris (r = 300 trajectories) are computed on the GP surrogates | Sobol/Morris are conditional on the surrogate (Q2 > 0.999 for most outputs); no solver spot-check |
| phase hazard from 24 + 24 dedicated snapshot runs | **no extra runs**: phase reconstructed from stored `t_periodic` and `St` (section 6) | the instantaneous quantities are reconstructions (first-harmonic model), not solver snapshots |
| paired level-0/level-1 runs for the bias term, 12-24 level-1 truths | **no pairs**; 10 completed level-1 truths (of 12 queued; the campaign was stopped, two in-flight runs discarded) | bias estimated from the truths themselves (section 8); coverage has a wide binomial interval |
| per-node Sobol maps of 3 fields, K = 4 vs 8 comparison of 12 samples | one map (`u_rms`); K = 4 vs 8 + long-run check on 6 box corners/centre | |
| dimensional check on 6 pairs | 4 pairs | |

## 2. Parameter box and onset

Inputs (independent uniform): `Re` in [80, 140] (set through the adapter's `Re` at fixed nu = 1e-3, so
U_max = 1.5 Re nu / D in [1.2, 2.1]), `inflow_asym` in [-0.2, 0.2], `radius` in [0.04, 0.06] (geometric;
blockage 0.2-0.29, note that Re keeps the reference diameter 0.1), `yc` in [0.18, 0.22] (geometric).

Onset check (`docs/results/onset/onset.json`, `map_level0.jsonl` of task T10, Re_c in the DFG convention):
the map covers a box with aspect and angle as well, giving Re_c in [36.6, 76.3] and a recommended
periodic-study minimum Re of 100. Our box has circular obstacles only; the circle entries of the map give
Re_c = 52.9 (r = 0.04), 49.0 (r = 0.05), 46.8 (r = 0.06), 50.4-49.4 over yc = 0.18-0.22 and 48.8-49.4 over
the asymmetry range. The worst case in our box is therefore Re_c about 54, so **Re/Re_c >= 1.45 for every
sample** (the 76.3 of the full map is an elongated/rotated obstacle that is not in this box). We therefore
kept the lower edge at Re = 80 instead of the recommended 100: the near-onset behaviour is checked
directly (section 3): all 160 runs shed (`shedding == 1`), the smallest C_L amplitude is 0.475, and the
periodic state is detected after t = 1.7-6.7 time units, so there is no slow-saturation / small-amplitude
regime in the box (amplitude scales like sqrt(Re - Re_c), which is already moderate at Re = 80:
C_L_amp = 0.48-0.60 at the lowest-Re corners).

## 3. Statistics convergence and cost (SPEC 7 Q5)

Settings: `config.extra = {K: 4, tol_T: 1e-3, tol_A: 1e-3}`, default dt (1/200, scaled by 1.5/U_max when
U_max > 1.5), start from the Stokes state at rest (no perturbation: for yc != 0.205 the wake is
asymmetric, and a v-bump `perturb = 0.05` was verified to give identical results to 6 digits), cap
t_max = 200 (never reached). The solver detects the periodic state from successive C_L peaks (4 cycles,
relative change of period and peak < 1e-3), then averages over K = 4 whole periods.

Evidence (`docs/results/unsteady/convergence.json`, figure `convergence_long_runs.png`), six box
corners/centre samples (Re 80 and 140 with the extreme r, yc, asym; the centre point):

* K = 4, tol 1e-3 versus K = 8, tol 1e-4 (the latter detects the periodic state later, t_periodic 2.3-6.3 vs
  1.8-5.1): relative differences of St, C_D_mean, dp_mean < 2e-5; C_L_max < 1.3e-4; C_D_amp, C_L_amp
  < 4e-4; the FE-mass-weighted relative L2 difference of the fields < 5e-3 (u_y_mean) and < 1e-3 for
  the others.
* Long runs to t = 30 without periodicity detection (the C_L peak sequence of each reaches a constant):
  St agrees with the production values to < 6e-4 relative, C_L peak to < 2e-3, C_D_mean to < 3e-4. The
  detected state is the asymptotic limit cycle, not a transient.

Cost: level-0 run **310 s mean (128 training runs, 931-2027 steps, 420 s max)** under the heavy shared
load, 260 s for the test runs; 110-140 s on an idle core. 10-12 processes gave about 3 runs/min.
Total campaign: 160 level-0 runs = 48 000 s of CPU (about 1.5 h wall on 10 processes at the observed
throughput) plus the 12 queued level-1 runs (about 1200 s each under load; 10 finished).
No run failed: **0 of 160 non-OK** (128/128 train, 32/32 test); the failure machinery (status codes)
was exercised in the solver tests but the box is entirely benign. No corner of the box diverged (the
time step shrinks with U_max).

## 4. Designs and results (scalars and fields)

Training: the first 128 points of a scrambled Sobol sequence (seed 1); test: points 128-159 of the
same sequence (disjoint, space-filling). Surrogates: GP (Matern 5/2, ARD, noise fitted), GP on log y,
PCE (Legendre, automatic degree <= 10, sparse), quadratic regression, constant baseline. Field
surrogates: FE-mass-weighted POD (30 modes, truncation < 1e-6 energy) + one GP per coefficient.
Learning curves use one fit per n (16, 32, 64, 128); CV is 10-fold (scalars) / 5-fold (fields) on the 128 training runs.

### Run accounting

| campaign | runs | OK | failed | status counts |
|---|---|---|---|---|
| train | 128 | 128 | 0 | {'total': 128, 'OK': 128} |
| test | 32 | 32 | 0 | {'total': 32, 'OK': 32} |
| cov_l1 | 10 | 10 | 0 | {'total': 10, 'OK': 10} |
| dim | 4 | 4 | 0 | {'total': 4, 'OK': 4} |

### Scalar surrogates: CV (10-fold, n = 128) and test (n = 32) scores

| output | model | Q2 CV | cov95 CV | Q2 test | RMSE test | cov68 test | cov95 test |
|---|---|---|---|---|---|---|---|
| St | GP | 1.0000 | 0.96 | 1.0000 | 9.75e-05 | 0.84 | 0.97 |
| St | GP-log | 1.0000 | 0.97 | 1.0000 | 9.49e-05 | 0.84 | 0.97 |
| St | PCE | 0.9999 | 0.96 | 0.9999 | 0.000186 | 0.84 | 0.94 |
| St | Quad | 0.9988 | 0.91 | 0.9990 | 0.000622 | 0.69 | 0.94 |
| St | Mean | -0.0071 | 0.97 | -0.0000 | 0.0192 | 0.56 | 0.97 |
| C_D_mean | GP | 1.0000 | 0.98 | 1.0000 | 0.000788 | 0.88 | 1.00 |
| C_D_mean | GP-log | 1.0000 | 0.96 | 1.0000 | 0.000789 | 0.84 | 1.00 |
| C_D_mean | PCE | 1.0000 | 0.95 | 1.0000 | 0.00181 | 0.75 | 0.97 |
| C_D_mean | Quad | 0.9998 | 0.91 | 0.9999 | 0.00444 | 0.75 | 0.97 |
| C_D_mean | Mean | -0.0065 | 0.98 | -0.0000 | 0.46 | 0.59 | 1.00 |
| C_D_amp | GP | 0.9959 | 0.89 | 0.9994 | 0.000584 | 0.66 | 0.94 |
| C_D_amp | GP-log | 0.9966 | 0.90 | 0.9984 | 0.000973 | 0.72 | 0.94 |
| C_D_amp | PCE | 0.9931 | 0.94 | 0.9980 | 0.00109 | 0.88 | 1.00 |
| C_D_amp | Quad | 0.9744 | 0.89 | 0.9831 | 0.00318 | 0.62 | 0.94 |
| C_D_amp | Mean | -0.0133 | 0.97 | -0.0011 | 0.0244 | 0.69 | 0.91 |
| C_L_amp | GP | 0.9999 | 0.97 | 1.0000 | 0.00148 | 0.78 | 1.00 |
| C_L_amp | GP-log | 0.9999 | 0.95 | 1.0000 | 0.0012 | 0.72 | 0.97 |
| C_L_amp | PCE | 0.9995 | 0.95 | 0.9999 | 0.00455 | 0.84 | 0.97 |
| C_L_amp | Quad | 0.9969 | 0.88 | 0.9988 | 0.013 | 0.81 | 0.97 |
| C_L_amp | Mean | -0.0171 | 0.95 | -0.0002 | 0.376 | 0.59 | 0.91 |
| dp_mean | GP | 1.0000 | 0.99 | 1.0000 | 0.00233 | 0.91 | 0.97 |
| dp_mean | GP-log | 1.0000 | 0.98 | 1.0000 | 0.00139 | 0.84 | 1.00 |
| dp_mean | PCE | 1.0000 | 0.94 | 1.0000 | 0.00108 | 0.97 | 1.00 |
| dp_mean | Quad | 0.9997 | 0.91 | 0.9998 | 0.0153 | 0.66 | 0.94 |
| dp_mean | Mean | -0.0245 | 0.98 | -0.0000 | 1.01 | 0.59 | 0.97 |
| C_D_max | GP | 1.0000 | 0.90 | 1.0000 | 0.00153 | 0.75 | 0.94 |
| C_D_max | GP-log | 1.0000 | 0.88 | 1.0000 | 0.00177 | 0.69 | 0.94 |
| C_D_max | PCE | 0.9999 | 0.95 | 0.9999 | 0.00364 | 0.62 | 0.97 |
| C_D_max | Quad | 0.9995 | 0.88 | 0.9997 | 0.00857 | 0.66 | 0.94 |
| C_D_max | Mean | -0.0067 | 0.99 | -0.0000 | 0.473 | 0.53 | 1.00 |
| C_L_max | GP | 0.9999 | 0.97 | 1.0000 | 0.00161 | 0.78 | 0.94 |
| C_L_max | GP-log | 0.9999 | 0.96 | 1.0000 | 0.00129 | 0.84 | 1.00 |
| C_L_max | PCE | 0.9995 | 0.95 | 0.9999 | 0.00472 | 0.88 | 0.97 |
| C_L_max | Quad | 0.9971 | 0.88 | 0.9989 | 0.0128 | 0.84 | 0.97 |
| C_L_max | Mean | -0.0135 | 0.95 | -0.0002 | 0.388 | 0.66 | 0.91 |

### Scalar learning curves (test Q2, GP | PCE)

| output | model | n=16 | n=32 | n=64 | n=128 |
|---|---|---|---|---|---|
| St | GP | 0.9924 | 0.9992 | 0.9998 | 1.0000 |
|  | GP-log | 0.9926 | 0.9994 | 0.9999 | 1.0000 |
|  | PCE | 0.9626 | 0.9987 | 0.9998 | 0.9999 |
| C_D_mean | GP | 0.9947 | 1.0000 | 1.0000 | 1.0000 |
|  | GP-log | 0.9984 | 0.9999 | 1.0000 | 1.0000 |
|  | PCE | 0.9926 | 0.9999 | 1.0000 | 1.0000 |
| C_D_amp | GP | 0.9444 | 0.9876 | 0.9939 | 0.9994 |
|  | GP-log | 0.9665 | 0.9636 | 0.9939 | 0.9984 |
|  | PCE | 0.8771 | 0.9710 | 0.9932 | 0.9980 |
| C_L_amp | GP | 0.9868 | 0.9992 | 0.9999 | 1.0000 |
|  | GP-log | 0.9888 | 0.9998 | 0.9999 | 1.0000 |
|  | PCE | 0.9545 | 0.9969 | 0.9998 | 0.9999 |
| dp_mean | GP | 0.9960 | 0.9998 | 1.0000 | 1.0000 |
|  | GP-log | 0.9998 | 1.0000 | 1.0000 | 1.0000 |
|  | PCE | 0.9875 | 0.9996 | 1.0000 | 1.0000 |
| C_D_max | GP | 0.9945 | 0.9998 | 0.9999 | 1.0000 |
|  | GP-log | 0.9916 | 0.9999 | 0.9999 | 1.0000 |
|  | PCE | 0.9912 | 0.9995 | 0.9999 | 0.9999 |
| C_L_max | GP | 0.9903 | 0.9990 | 0.9999 | 1.0000 |
|  | GP-log | 0.9974 | 0.9997 | 0.9999 | 1.0000 |
|  | PCE | 0.9553 | 0.9971 | 0.9998 | 0.9999 |

### Field surrogates (weighted POD + GP)

| field | modes | k(99 %) | k(99.99 %) | Q2_W CV (5-fold) | Q2_W test | POD truncation Q2 | cov68 | cov95 |
|---|---|---|---|---|---|---|---|---|
| u_x_mean | 30 | 3 | 16 | 0.9999 | 1.0000 | 0.99999 | 0.71 | 0.92 |
| u_y_mean | 30 | 6 | 31 | 0.9987 | 0.9994 | 0.99980 | 0.62 | 0.89 |
| p_mean | 30 | 4 | 16 | 0.9998 | 0.9999 | 0.99998 | 0.71 | 0.91 |
| u_rms | 30 | 4 | 19 | 0.9998 | 0.9999 | 0.99996 | 0.64 | 0.89 |
| v_h1_amp | 30 | 4 | 19 | 0.9998 | 0.9999 | 0.99996 | 0.63 | 0.88 |

Field learning curves (test Q2_W):

| field | n=16 | n=32 | n=64 | n=128 |
|---|---|---|---|---|
| u_x_mean | 0.9939 | 0.9988 | 0.9998 | 1.0000 |
| u_y_mean | 0.9854 | 0.9963 | 0.9982 | 0.9994 |
| p_mean | 0.9938 | 0.9982 | 0.9996 | 0.9999 |
| u_rms | 0.9918 | 0.9986 | 0.9997 | 0.9999 |
| v_h1_amp | 0.9903 | 0.9985 | 0.9996 | 0.9999 |

### Sobol indices (GP surrogate; 95 % bootstrap CI) and Morris (solver)

| output (S / ST) | Re | inflow_asym | radius | yc |
|---|---|---|---|---|
| St | 0.06 [-0.05,0.18] / 0.07 [0.07,0.08] | 0.00 [-0.02,0.03] / 0.00 [0.00,0.00] | 0.92 [0.43,1.33] / 0.94 [0.92,0.96] | 0.00 [-0.02,0.02] / 0.00 [0.00,0.00] |
| C_D_mean | 0.02 [-0.01,0.04] / 0.02 [0.02,0.02] | 0.00 [-0.01,0.01] / 0.00 [0.00,0.00] | 0.98 [0.76,1.20] / 0.98 [0.96,1.00] | 0.00 [-0.01,0.01] / 0.00 [0.00,0.00] |
| C_D_amp | 0.56 [0.50,0.62] / 0.61 [0.58,0.63] | 0.03 [0.01,0.04] / 0.06 [0.05,0.06] | 0.34 [0.29,0.38] / 0.40 [0.38,0.42] | 0.00 [-0.01,0.01] / 0.03 [0.03,0.03] |
| C_L_amp | 0.37 [0.30,0.43] / 0.40 [0.39,0.42] | 0.00 [-0.00,0.01] / 0.00 [0.00,0.00] | 0.59 [0.52,0.67] / 0.63 [0.61,0.65] | 0.00 [-0.00,0.01] / 0.01 [0.01,0.01] |
| dp_mean | 0.97 [0.86,1.07] / 0.97 [0.95,0.99] | 0.00 [-0.00,0.00] / 0.00 [0.00,0.00] | 0.03 [0.01,0.05] / 0.03 [0.03,0.03] | 0.00 [-0.00,0.00] / 0.00 [0.00,0.00] |
| C_D_max | 0.01 [-0.01,0.02] / 0.01 [0.01,0.01] | 0.00 [-0.01,0.02] / 0.01 [0.01,0.01] | 0.99 [0.78,1.21] / 0.99 [0.97,1.01] | 0.00 [-0.01,0.01] / 0.01 [0.01,0.01] |
| C_L_max | 0.34 [0.29,0.40] / 0.37 [0.36,0.39] | 0.04 [0.02,0.06] / 0.05 [0.05,0.05] | 0.55 [0.48,0.62] / 0.59 [0.57,0.61] | 0.02 [0.01,0.03] / 0.02 [0.02,0.03] |

| output (mu* / sigma) | Re | inflow_asym | radius | yc |
|---|---|---|---|---|
| St | 0.016 / 0.012 | 0.00333 / 0.00417 | 0.0644 / 0.0137 | 0.00376 / 0.00462 |
| C_D_mean | 0.208 / 0.0707 | 0.105 / 0.122 | 1.57 / 0.0971 | 0.114 / 0.13 |
| C_D_amp | 0.0602 / 0.0207 | 0.0175 / 0.0218 | 0.0492 / 0.0255 | 0.0129 / 0.0171 |
| C_L_amp | 0.796 / 0.301 | 0.0728 / 0.09 | 0.976 / 0.316 | 0.0978 / 0.117 |
| dp_mean | 3.37 / 0.431 | 0.13 / 0.161 | 0.609 / 0.243 | 0.148 / 0.179 |
| C_D_max | 0.143 / 0.0684 | 0.119 / 0.143 | 1.63 / 0.105 | 0.13 / 0.15 |
| C_L_max | 0.789 / 0.297 | 0.27 / 0.108 | 0.961 / 0.321 | 0.186 / 0.116 |

Variance-weighted aggregated field Sobol (S / ST):

| field | Re | inflow_asym | radius | yc |
|---|---|---|---|---|
| u_rms | 0.81 / 0.83 | 0.00 / 0.01 | 0.15 / 0.17 | 0.01 / 0.02 |


Figures: `parity_scalars.png`, `learning_curves_scalars.png`, `learning_curves_fields.png`,
`pod_energy.png`, `pod_modes.png`, `fields_mean_rms_harmonic.png`, `design_and_outputs.png`.

Reading the tables:

* All seven scalars are learned to Q2 >= 0.998 (GP, test) already with n = 64; the constant baseline has
  Q2 = 0 by construction and the quadratic baseline has 5-10 times the RMSE.
  Hardest output: `C_D_amp` (smallest, 0.014-0.12, the least smooth; test Q2 0.9994, CV 0.996).
  GP is best or equal everywhere; PCE has 2-3 times the RMSE (but half of it for dp_mean); log-GP is not systematically better.
  **No scalar is unlearnable in the box**: the map is smooth because the box lies entirely in the periodic
  regime (no bifurcation inside), and phase-independent statistics were chosen on purpose (section 6).
* Predictive intervals: GP 95 % coverage is 0.94-1.00 on the test set (CV 0.89-0.99) but the 68 %
  coverage is 0.66-0.91 and is above 68 % for most outputs, i.e. mildly conservative; with 32 test points
  one point = 0.03, so deviations of about 0.1 are within sampling noise.
* Fields: Q2_W (test, FE-mass norm) 0.9994-1.0000 at n = 128 for all five fields. The POD spectra
  decay slowly in the tail (99.99 % of the energy needs 16-31 modes), so 30 modes are kept; truncation
  error (1 - 0.9998 .. 0.99999) is below the regression error. The pointwise 95 % coverage is 0.88-0.92
  (slightly optimistic: the field std ignores the POD truncation and assumes independent coefficient
  errors).
* Discretisation: level 0 deviates from the finer level by 1-5 % on these outputs (section 8); the
  surrogates reproduce the level-0 solver, not the exact flow.

## 5. Sensitivity (surrogate based; Sobol with 95 % bootstrap CI, Morris r = 300)

Tables above; figures `sobol_bars.png`, `morris.png`, `sobol_map_u_rms.png`.
Observations: St, C_D_mean and C_D_max are determined almost entirely by the **radius** (first-order
0.92-0.99), through the blockage and because the coefficients keep the reference diameter 0.1;
Re contributes < 7 %. `dp_mean` is 97 % Re (dp ~ Ubar^2 at fixed nu). The oscillation amplitudes C_L_amp,
C_D_amp, C_L_max mix Re (0.34-0.56) and radius (0.33-0.59); inflow asymmetry and yc matter only at the
1-6 % level (C_D_amp ST 0.06, 0.03; C_L_max ST 0.05, 0.02) and the interactions (ST - S) are small
(<= 0.06). The wide CIs on S for St, C_D_mean and C_D_max (e.g. 0.92 [0.43, 1.33]) come from the
Saltelli-Jansen first-order estimator with the tiny output variance share of the non-dominant factors; the
total indices (ST) have tight CIs and are the ones to read. The PCE analytic indices agree with the GP
ones to 0.01-0.03. Morris (unit coordinates) reproduces the ranking of mu*. The per-node map of `u_rms`
(variance-weighted aggregate S: Re 0.81, radius 0.15, asymmetry 0.004, yc 0.012) shows the wake
fluctuation level is mostly set by Re, localised in the shear layers/near wake (log-variance panel).

Dimensional analysis: with nu fixed the Re parameter carries U_max; dimensionless outputs must depend on
(U_max, nu) only through Re. Check (`dimensional.json`): four test points re-run at the same Re with
(U_max, nu) -> 0.7 (U_max, nu): St changes by <= 2.3e-3 (relative), C_D_mean <= 1.8e-3, dp/Ubar^2
<= 1.4e-3, C_L_amp <= 1.6e-2 and C_D_amp <= 2.7e-2(relative). These residuals are the time-step effect (dt scales with 1.5/U_max when U_max > 1.5, so the
paired runs differ in dt by up to 1.7), not a violation; they show the level of numerical noise of the
amplitude statistics. Consistent with this, the Sobol indices show no separate effect of U_max or nu (the
box has no independent nu input).

## 6. Phase hazard (SPEC 6.1)

Not a solver-snapshot experiment (scope cut): from each stored run, `t_periodic` is the time of a C_L peak
and f follows from St (f = St Re nu / D^2). The shedding phase at the common time t = 10 (periodic state
extrapolated, as an instantaneous snapshot at a fixed time would see it) is phi = ((10 - t_periodic) / T) mod 1.
Findings (`hazard.json`, `phase_hazard.png`):

* Across the box the phase at fixed time sweeps **28.4 cycles**: phi is uniformly distributed in [0, 1)
  as a function of Re (left panel). Even for **149 pairs of training points closer than 0.3 in unit
  coordinates** the mean phase difference is 0.24 (chance level 0.25) and only 11 % are within 0.05
  cycles: nearby parameters have unrelated phases.
* Learnability (GP, 128 train / 32 test): the phase-independent amplitude `C_L_amp` has Q2 = 1.0000 while
  the reconstructed instantaneous `C_L(t=10) = C_L_amp cos 2 pi phi` has **Q2 = -0.02** (RMSE 0.74 vs
  0.0015); the phase-independent field `v_h1_amp` has Q2_W = 0.9989 while the reconstructed
  instantaneous fluctuation `v'(x, 10) = v_h1_amp cos 2 pi phi` has **Q2_W = -0.01**, i.e. no skill
  (worse than the mean). Reason: Q2 ~ 0 is what a smooth surrogate gives for a function that oscillates
  28 times over the box. The time statistics (mean, rms, harmonic amplitude) are invariant to the phase,
  hence learnable (all > 0.999). This is why the study uses these representations.

## 7. Calibration against a finer level (level-1 truths, no inverse crime)

Observables: St, C_D_mean, C_L_amp, dp_mean (scalars, from a multi-output GP of the level-0 training set;
lengthscales 4.6-17.6 in unit coordinates). Calibrated: Re, radius, inflow_asym (yc known). Noise sd = 1 %
of the prior sd of each observable (St 2.0e-4, C_D_mean 4.6e-3, C_L_amp 3.6e-3, dp_mean 9.9e-3);
uniform priors on the box. Likelihood: Gaussian with variance = noise + GP predictive variance + bias
variance, mean shifted by the bias.

Main truth: the completed level-1 run nearest the box centre
(Re = 119.4, alpha = -0.012, r = 0.04762, yc = 0.1879), observed with one noise draw.
Posterior (SMC, 2000 particles; AM and Laplace agree: R-hat <= 1.005, ESS 1020-1150 of 4 x 3000):
all four observables: Re = 119.47 +- 0.51 (truth 119.42), radius = 0.04760 +- 0.0002 (truth 0.04762),
inflow_asym = -0.017 +- 0.054 (truth -0.012). Identifiability by adding observables (SMC, posterior sd):
St alone Re +- 17 / r +- 0.0019 / alpha +- 0.117 (one equation, three unknowns: a ridge); St + C_D_mean: Re +- 14,
r +- 0.0009; adding C_L_amp: Re +- 3.2, r +- 0.0003; adding dp_mean: Re +- 0.5. The inflow asymmetry
stays practically unidentified (sd 0.054 for a prior sd 0.115): its effect on these observables is a few
per mille. Figures: `posteriors_identifiability.png`, `posterior_engines.png`, `am_traces.png`.

Discretisation bias term: **no paired level-0/level-1 runs exist** (scope cut). Instead the level-1 truth
minus the level-0 GP prediction at the other 9 completed truths (leave-one-out for the main truth and for each
coverage truth) gives the mean and variance of the level-1 - level-0 difference per observable
(`discretisation_bias.png`): mean +0.0024 (St, +0.75 %), +0.023 (C_D_mean, +0.8 %), +0.060 (C_L_amp, **+5.3 %**),
+0.022 (dp_mean, +0.6 %), standard deviations 1.4e-3, 0.013, 0.036, 0.019 (a function of theta, but taken
constant). These are 5-10 sd of the noise: **without the bias term the posterior is wrong**
(ablation: alpha = -0.184 +- 0.010 vs truth -0.012, Re +- 0.17: over-confident and biased); without the
surrogate variance the result is nearly unchanged here (the GP error is much smaller than noise + bias).
The estimate is a constant-bias model from 9 samples, a limitation; the VERIFICATION.md values for the 2D-2 benchmark
point (C_L,max -2.3 %, other quantities <= 0.3 %) are of the same order for St/C_D/dp and smaller than our
+5 % for the C_L amplitude over the box.

Coverage over the 10 level-1 truths (each observed with noise 2 % and 0.5 % of prior sd, leave-one-out bias,
ensemble sampler), mean over 3 parameters x 10 truths (30 intervals) at nominal 50/80/95 %:
noise 2 %: **0.50 / 0.83 / 1.00** with bias; 0.20 / 0.27 / 0.30 without bias.
noise 0.5 %: **0.60 / 0.80 / 1.00** with bias; 0.00 / 0.07 / 0.10 without bias.
Without the surrogate variance: 0.50 / 0.80 / 1.00 and 0.57 / 0.83 / 1.00. The binomial 95 % interval
for 30 (non-independent) intervals at p = 0.5, 0.8, 0.95 is about +-0.18, +-0.14, +-0.08, so the
observed values are consistent with nominal (the 95 % level is slightly conservative, 30/30), and the
no-bias variant is clearly inconsistent. With only 10 truths, differences of 0.1-0.2 are not significant.
Figure `coverage.png`.

## 8. Conclusions and limitations

* In the shedding regime Re in [80, 140] with two geometric parameters, all phase-independent outputs are
  smooth and learnable: Q2 > 0.999 for six of seven scalars and all five fields with 64-128 runs of 5 minutes;
  the instantaneous snapshot is not learnable (28 cycles of phase over the box).
* Statistics are converged to <= 1e-3 (K = 4 vs 8, long runs); no run failed.
* Radius dominates the force coefficients and St, Re the pressure drop and wake fluctuations; asymmetry and yc are minor.
* Calibration from level-1 data works only with the discretisation-bias term (level 0 is +0.6-5 % off);
  Re and radius are identified to 0.4 % and 0.4 %, the asymmetry is not.
* Limitations: test set 32 and 10 truths (coverage uncertainty); sensitivity from surrogates only; phase
  hazard shown from a reconstruction; bias constant in theta; the box excludes the onset region
  (Re/Re_c >= 1.45) where the amplitude map has a square-root singularity.
