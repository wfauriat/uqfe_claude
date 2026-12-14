# Task T04-uqkit-surrogates: weighted POD, Gaussian process, PCE, field surrogate, cross-validation

Own these files (create them): `src/uqkit/reduction.py`, `src/uqkit/surrogates/__init__.py`,
`surrogates/gp.py`, `surrogates/pce.py`, `surrogates/field.py`, `surrogates/linear.py`,
`surrogates/validation.py`, `tests/uqkit/test_reduction.py`, `test_gp.py`, `test_pce.py`,
`test_field_surrogate.py`, `test_validation.py`. Do not edit `src/uqkit/model.py` or
`src/uqkit/testfunctions.py` (coordinator-owned; use the latter for test functions). Another worker writes
`uqkit/space.py` concurrently (distributions expose a `germ` attribute: ("legendre"...) for Uniform,
("hermite"...) for Normal); your code must NOT depend on it — PCE takes plain per-dimension germ names
("legendre" on [-1,1] or "hermite" standard normal) and inputs already in germ coordinates, with a thin
optional helper accepting bounds for uniform inputs. uqkit must never import ufe.

Required (all own code; sklearn only as a test oracle)
- `reduction.py`: `WeightedPOD(W=None, n_modes=None, energy=None)`: fit(F (n, m)) centres snapshots and
  computes W-orthonormal modes by the method of snapshots (K = Fc W Fc^T, eigh) or via a W-Cholesky route
  when m is small; `transform(F) -> coeffs`, `inverse_transform(coeffs)`, `explained_energy`,
  `reconstruction_error(F)` in the W-norm. W may be scipy sparse or dense SPD, or None (Euclidean).
- `surrogates/gp.py`: `GaussianProcess(kernel="matern52"|"rbf", ard=True, mean="constant"|"zero"|
  "linear", noise="fit"|float|None)`: inputs scaled to unit box internally, outputs standardised; kernel
  hyperparameters (length-scales, variance, nugget) by maximising the log marginal likelihood (analytic
  gradients, L-BFGS-B, multi-start, sensible bounds); mean treated by generalised least squares (universal
  kriging, variance includes mean-estimation term); `predict(X, return_std)`, `predict_cov`,
  `loo()` closed form (Dubrule 1983) returning LOO means and variances; `sample_y`. Multi-output: fit
  independent GPs per column of y (loop over outputs is fine).
- `surrogates/pce.py`: orthonormal Legendre/Hermite polynomials, total-degree or hyperbolic (q-norm)
  multi-index sets, least-squares fit (with optional degree selection by closed-form LOO error), optional
  sparse fit (LARS or OMP, own implementation, LOO model selection), `predict`, `mean`, `variance`,
  `sobol_indices()` (first + total from coefficients, Sudret 2008).
- `surrogates/linear.py`: baseline `LinearRegression` (with optional quadratic features) and
  `MeanPredictor`, same API.
- `surrogates/field.py`: `FieldSurrogate(reducer, regressor_factory, n_modes/energy)`: fits the reduction
  then one regressor per retained coefficient; `predict(X, return_std)` returns field mean and pointwise
  std (from coefficient variances; document the independence assumption), plus `predict_coeffs`.
- `surrogates/validation.py`: `q2(y, yhat)`, `rmse`, `coverage(y, mean, std, level)`, standardised
  residuals; `cross_validate(factory, X, y, k=10|"loo", seed)` returning dict of Q², RMSE, coverage at
  68/95 %, per output; field version with Q² in the W-norm; `learning_curve(factory, X, y, sizes, n_rep)`.
- API conventions: `fit(X, y) -> self`, `predict(X, return_std=False)`; y may be (n,) or (n, p).

Known-answer tests (SPEC §5): GP interpolates noise-free data (fixed tiny nugget) and has calibrated
predictive intervals on Branin/Ishigami held-out data (95 % coverage roughly 0.85–1.0); GP LOO closed form
equals brute-force LOO; PCE exact on polynomials (recover coefficients of a random total-degree-3
polynomial in Legendre and Hermite bases to 1e-10); PCE Sobol of Ishigami with degree ~10 within 0.02 of
analytic; weighted POD equals the optimal reduction in the weighted norm (compare to Euclidean POD of
L^T F with W = L L^T on a small dense SPD W: same reconstruction errors; modes W-orthonormal); weighted POD
error equals sum of discarded eigenvalues; field surrogate on a synthetic parametrised field
(e.g. f(x; θ) on a 1-D grid with nonuniform weights) gets Q² > 0.99. Keep the test suite < 20 s.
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
