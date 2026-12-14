# Task T05-uqkit-sa-calib: Sobol & Morris sensitivity analysis, Bayesian calibration engines

Own these files (create them): `src/uqkit/sensitivity.py`, `src/uqkit/calibration/__init__.py`,
`calibration/likelihood.py`, `calibration/laplace.py`, `calibration/mcmc.py`, `calibration/smc.py`,
`calibration/diagnostics.py`, `calibration/coverage.py`, `tests/uqkit/test_sensitivity.py`,
`test_calibration.py`. Do not edit `src/uqkit/model.py` or `src/uqkit/testfunctions.py`
(coordinator-owned; use the latter's ishigami / sobol_g with analytic indices). Other workers concurrently
write `uqkit/space.py`, `uqkit/doe.py` (Saltelli and Morris designs), and `uqkit/surrogates/`; do NOT depend
on them: your functions take numpy arrays and plain callables. uqkit must never import ufe.

Required
- `sensitivity.py`:
  - `sobol_from_saltelli(yA (n,[m]), yB, yAB (d, n, [m]), n_boot=..., conf=0.95, seed)`: first order
    (Saltelli et al. 2010 estimator), total (Jansen 1999), bootstrap confidence intervals (percentile);
    vector outputs (m) give per-node first/total maps (vectorised over m); handle NaN rows (failed runs) by
    dropping the affected base-sample row across A, B, AB and reporting the count.
  - `sobol_indices(f, sampler_unit_to_x, d, n, seed, ...)`: convenience wrapper that draws A, B from a
    scrambled Sobol sequence (scipy.stats.qmc) in [0,1]^(2d), maps them with `sampler_unit_to_x`, builds
    AB_i itself, evaluates `f` batch-wise and calls the estimator. Returns a result dataclass (S, ST,
    S_conf, ST_conf, var, n_dropped).
  - `morris_indices(trajectories (r, d+1, d), Y (r, d+1), delta=None)`: elementary effects, mu, mu*, sigma
    (Morris 1991; Campolongo 2007), with bootstrap CI on mu*. Include a small helper in tests to build
    trajectories (the doe module will provide the production generator).
- `calibration/likelihood.py`: `GaussianLikelihood(y_obs (k,), noise_cov (k,k) or (k,) or scalar,
  predictor)`: predictor(θ (d,)) -> mean (k,) or (mean, var (k,)) or (mean, cov (k,k)); log-likelihood
  uses Σ = noise + surrogate covariance (SPEC U-g: surrogate uncertainty included); vectorised variant for
  a batch of θ when predictor supports it. `LogPosterior(loglik, logprior, bounds=None)` (−inf outside
  bounds), plus simple priors (independent uniform / normal) helpers.
- `calibration/laplace.py`: MAP by multi-start scipy.optimize (bounded), Hessian by central finite
  differences (step scaled to parameter range), Gaussian posterior (mean, cov, samples).
- `calibration/mcmc.py`: adaptive Metropolis (Haario et al. 2001) with multiple independent chains,
  burn-in/adaptation, thinning; and an affine-invariant ensemble sampler (Goodman & Weare 2010, own
  implementation, stretch move). Returns samples (chains, draws, d) + acceptance rates.
- `calibration/smc.py`: tempered SMC (adaptive tempering by ESS bisection, systematic resampling, MH
  rejuvenation moves with covariance from particles), returns weighted/resampled particles and log
  evidence estimate.
- `calibration/diagnostics.py`: split-R̂ (Gelman et al., BDA3; optionally rank-normalised, Vehtari 2021),
  effective sample size (Geyer initial monotone sequence), MCSE, summary table.
- `calibration/coverage.py`: given repeated synthetic truths θ*_j and posterior samples, empirical coverage
  of central credible intervals per parameter at levels (e.g. 50/80/95 %).

Known-answer tests (SPEC §5): Sobol of Ishigami within the (slightly widened) bootstrap CIs of the analytic
values with n ~ 2^13 and of the g-function; per-node maps equal scalar results column-by-column; Morris
ranks Ishigami factors correctly (mu* of x3 > 0, sigma of x3 large); every calibration engine (Laplace,
adaptive Metropolis, ensemble, SMC) recovers the conjugate linear-Gaussian posterior (y = Gθ + ε, Gaussian
prior): posterior mean within a few MCSE and covariance within ~10 %; surrogate variance inflates the
posterior as predicted analytically; R̂ ≈ 1 and ESS reasonable on that problem; R̂ detects non-mixed
chains. Coverage utility on the conjugate problem gives near-nominal coverage. Tests < 20 s total
(keep sample sizes modest; mark longer ones slow).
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
