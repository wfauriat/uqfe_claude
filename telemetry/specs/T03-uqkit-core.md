# Task T03-uqkit-core: parameter spaces, datasets, designs of experiments, resumable parallel studies

Own these files (create them): `src/uqkit/space.py`, `src/uqkit/data.py`, `src/uqkit/doe.py`,
`src/uqkit/study.py`, `src/uqkit/hashing.py`, `tests/uqkit/test_space.py`, `test_data.py`, `test_doe.py`,
`test_study.py`. Do not edit `src/uqkit/model.py` (frozen contract: Model, ModelResult, Status) nor
`src/uqkit/testfunctions.py` (shared, coordinator-owned). Other workers concurrently write
`uqkit/reduction.py`, `uqkit/surrogates/`, `uqkit/sensitivity.py`, `uqkit/calibration/`.
uqkit must never import ufe.

Required API
- `space.py`: marginal distributions as small classes with `pdf, logpdf, cdf, ppf, sample(n, rng), mean,
  std, support` and `to_dict()/from_dict()`: Uniform(lo, hi), Normal(mu, sigma), TruncatedNormal(mu, sigma,
  lo, hi), LogUniform(lo, hi), LogNormal(mu_log, sigma_log), Beta(alpha, beta, lo, hi), Dirac(value)
  (scipy.special / scipy.stats marginals allowed). Each distribution exposes `germ` for polynomial chaos:
  ("legendre", affine map to [-1,1]) for Uniform, ("hermite", standardisation) for Normal, None otherwise
  (then PCE uses the isoprobabilistic transform via the unit cube).
  `Parameter(name, dist, role="uncertain", unit="", description="")` with roles
  `uncertain | design | calibrated | fixed`; a fixed parameter has a Dirac/nominal value.
  `ParameterSpace(params)`: names, dim, `subset(roles=...)`, `to_unit(X)`/`from_unit(U)` (marginal CDF
  maps to the canonical unit hypercube), `sample(n, rng)`, `logpdf(X)`, `nominal()`, `as_dicts(X)` (rows ->
  list of dicts including fixed parameters), `to_dict/from_dict` (JSON serialisable), `bounds()` (finite
  bounds or quantile-based).
- `hashing.py`: `config_hash(obj) -> str` (sha256 of canonical JSON: sorted keys, floats with repr,
  numpy scalars/arrays converted) and `short_hash`.
- `doe.py` (all return physical X and optionally unit U; deterministic given seed): `monte_carlo`,
  `latin_hypercube` (own implementation; optional maximin by restarts), `sobol_sequence` (scipy.stats.qmc,
  scrambled, power-of-two warning), `saltelli_design(space, n, seed)` returning A, B and AB_i
  (Saltelli 2010 radial scheme: AB_i = A with column i from B) plus a stacking helper to evaluate all rows
  in one batch and unstack outputs; `morris_design(space, r, levels=4, seed, n_candidates=None)` (Morris
  1991 trajectories; optional Campolongo 2007 spread-maximising selection), returning trajectories
  (r, d+1, d) and the changed-factor index per step and the step sign/size (Δ). Cite sources.
- `data.py`: `Dataset` with param names, X (n,d), status (n,) int, scalars dict[name -> (n,)], fields
  dict[name -> (n,m)], run_ids, info list; `from_results(space_or_names, X, results)`,
  `ok_mask`, `subset(mask)`, `concat`, `save(path)` / `load(path)` (npz + json sidecar), `summary()`
  (counts per status). Non-OK rows store NaN outputs but keep their status.
- `study.py`: `Study(model, space, directory, model_id: str)`; `run(X or list of dicts, n_workers=1,
  timeout=None, progress=True) -> Dataset`. Each run is keyed by config_hash({model_id, params}) and
  stored atomically as `directory/runs/<hash>.npz` (+ json) as soon as it finishes; re-running skips
  existing results (resumability); exceptions inside the model are caught -> Status.ERROR with the
  traceback text in info; per-run wall time recorded in info["wall_time"]. Parallel execution with
  `concurrent.futures.ProcessPoolExecutor` (spawn or forkserver context; model must be picklable;
  set OMP/MKL/OPENBLAS threads to 1 in workers). Provide `throughput_benchmark(model, X, worker_counts)`
  returning runs/s per worker count.

Tests (fast): distribution cdf/ppf round trips and moments, unit mapping round trips, JSON round trip of a
space, LHS stratification (each 1/n bin hit exactly once per dimension), Sobol balance, Saltelli shapes,
Morris one-factor-at-a-time structure, hash stability (dict order, numpy types), study resumability (run
subset, re-run full set: only the new ones execute — count calls via files), failing rows recorded with
status, 2-worker parallel run with a module-level picklable toy model.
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
