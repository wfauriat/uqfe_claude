# uqfe: an owned 2D flow solver for the DFG cylinder, and an owned UQ library

Three packages in one repository (all numerics written in the project, see "Ground rules"):

| package | what it is | imports |
|---|---|---|
| `ufe` (`src/ufe`) | 2D incompressible Navier–Stokes finite-element solver with its own mesh generator; reproduces the DFG "flow around a cylinder" benchmark (Schäfer & Turek 1996), steady (2D-1) and periodic vortex street (2D-2). Taylor–Hood P2/P1, isoparametric curved obstacle, Picard/Newton and BDF2 solvers. | numpy, scipy |
| `uqkit` (`src/uqkit`) | solver-independent UQ library for scalar and field outputs: parameter spaces, designs of experiments, resumable parallel studies, weighted POD, GP / PCE / field surrogates, Sobol and Morris sensitivity, Bayesian calibration (Laplace, adaptive Metropolis, ensemble sampler, tempered SMC). | numpy, scipy |
| `ufe_uq` (`src/ufe_uq`) | thin adapter `CylinderModel`: a `ufe` run as a `uqkit` model (the only module importing both). | both |

`uqkit` never imports `ufe`, and `ufe` never imports `uqkit` (enforced by `tests/test_independence.py`).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.13 (the project accepts >= 3.12).

```bash
uv sync                      # creates .venv with numpy, scipy, matplotlib + dev tools
uv run pytest                # fast tests only (slow ones are deselected by default)
uv run ruff check . && uv run ruff format --check .
```

The fast suite has 127 tests; on a loaded 20-thread machine with `OMP_NUM_THREADS=1` it took 2 min 19 s
(see `docs/VERIFICATION.md`).

## Quickstart

All snippets below were run on this repository (timings on a shared workstation).

**DFG 2D-1 (Re = 20, steady), about 9 s including imports:**

```python
from ufe.dfg.case import DFGConfig
from ufe.dfg.steady import run_steady

res = run_steady(DFGConfig(level=0, U_max=0.3, mode="steady"))
print(res.status.name, {k: round(v, 5) for k, v in res.scalars.items()})
# OK {'C_D': 5.57914, 'C_L': 0.01051, 'dp': 0.11749, 'L_a': 0.08456, 'Re': 20.0}
```

Mesh levels 0/1/2 are 2833 / 8212 / 26158 triangles (13161 / 37609 / 118781 unknowns); the Schäfer–Turek
intervals are met on all three (`docs/VERIFICATION.md`).

**DFG 2D-2 (Re = 100, periodic shedding), level 0, 136 s in the verification run, 5 min 48 s when re-run for this README on a loaded machine:**

```python
from ufe.dfg.case import DFGConfig
from ufe.dfg.unsteady import run_unsteady

cfg = DFGConfig(level=0, U_max=1.5, mode="unsteady")  # dt = 1/200 by default
res = run_unsteady(cfg, checkpoint_dir="runs/quickstart_2d2")  # restartable, keyed by cfg.hash()
print(res.status.name, {k: round(v, 4) for k, v in res.scalars.items()})
# OK {'C_D_max': 3.2202, 'C_D_mean': 3.1895, 'C_D_amp': 0.0306, 'C_L_max': 0.9692, ...,
#     'St': 0.3015, 'dp_half': 2.481, ...}
```

`res.scalars` holds `C_D_max, C_D_mean, C_D_amp, C_L_max, C_L_amp, C_L_rms, St, dp_half, dp_mean,
t_periodic, shedding`; `res.fields` the phase-independent fields (time mean, RMS, first harmonic).
Failures are returned as a status (`DIVERGED`, `NOT_CONVERGED`, `INVALID_INPUT`, ...), never as NaN with
status OK.

**uqkit on the Ishigami function: design, GP surrogate, Sobol indices (about 5 s):**

```python
import numpy as np
from uqkit.doe import saltelli_design, sobol_sequence
from uqkit.sensitivity import sobol_from_saltelli
from uqkit.space import Parameter, ParameterSpace, Uniform
from uqkit.surrogates.gp import GaussianProcess
from uqkit.testfunctions import ishigami, ishigami_sobol

space = ParameterSpace([Parameter(f"x{i}", Uniform(-np.pi, np.pi)) for i in range(3)])
X = sobol_sequence(space, 256, seed=1)  # design
gp = GaussianProcess().fit(X, ishigami(X))  # surrogate
d = saltelli_design(space, 1024, seed=2)  # Sobol design, 1024 * 5 points
yA, yB, yAB = d.unstack(gp.predict(d.stack()))
res = sobol_from_saltelli(yA, yB, yAB)
S_ex, ST_ex, _ = ishigami_sobol()
print("S  ", res.S.round(3), "exact", S_ex.round(3))
print("ST ", res.ST.round(3), "exact", ST_ex.round(3))
# S   [ 0.307  0.461 -0.018] exact [0.314 0.442 0.   ]
# ST  [ 0.543  0.453  0.227] exact [0.558 0.442 0.244]
```

**Solver as a UQ model: `ufe_uq.CylinderModel` with `uqkit.study.Study` (4 runs, 2 workers, about 19 s):**

```python
from uqkit.doe import latin_hypercube
from uqkit.space import Parameter, ParameterSpace, Uniform
from uqkit.study import Study
from ufe_uq import CylinderModel

if __name__ == "__main__":  # required: pool workers re-import the main module
    space = ParameterSpace([Parameter("Re", Uniform(10, 30)), Parameter("yc", Uniform(0.18, 0.22))])
    X = latin_hypercube(space, 4, seed=0)
    study = Study(CylinderModel(level=0, mode="steady"), space, "runs/quickstart_study", "demo")
    ds = study.run(X, n_workers=2, progress=False)  # resumable: a re-run reuses the cache
    print(ds.summary(), ds.scalars["C_D"].round(3), ds.fields["speed"].shape)
# {'total': 4, 'OK': 4} [4.742 5.075 5.685 6.921] (4, 5831)
```

Adapter parameter names: `Re` (or `U_max`), `nu`, `inflow_asym`, `xc`, `yc`, `radius`, `aspect`
(b/a at fixed area), `angle`, and for unsteady runs `dt`, `t_end`. Fields carry FE-mass weights on the
reference geometry via `model.field_weights(name)`.

## Scripts

Run with `uv run python scripts/<name>.py`. Costs are wall times on the shared 20-thread workstation.

| script | produces | approximate cost |
|---|---|---|
| `verify_fem.py` | `docs/verification/fem_convergence.md` (Poisson, Stokes, curved boundary, disk area orders) | not timed (small meshes) |
| `dfg_2d1.py [--levels 0 1 2]` | `docs/verification/dfg_2d1.md` (steady benchmark per level) | 2.9 / 8.9 / 44.5 s solve time for levels 0 / 1 / 2 |
| `dfg_2d2.py run/tg/cost/report` | `docs/verification/dfg_2d2.md` and `dfg_2d2_runs/*.json` (2D-2 per level and dt, Taylor–Green order, per-step cost) | level 0 2 min per run, level 1 7–10 min, level 2 36–49 min |
| `cost_scaling.py [--quick]` | `docs/verification/cost.md` (cost per run, throughput versus workers) | not timed (level-0 steady run 2.5 s median, see cost.md) |
| `plot_meshes.py` | `docs/figures/mesh_*.png`, mesh statistics | not timed |
| `study_steady.py [--stage ...] [--workers N]` | steady end-to-end study: `docs/STUDY_STEADY.md`, `docs/results/steady/`, `docs/figures/steady/` | about 45 min (resumable, cache in `runs/`) |
| `study_unsteady.py --stage ...` | periodic-regime study: `docs/STUDY_UNSTEADY.md`, `docs/results/unsteady/`, `docs/figures/unsteady/` | hours (see STUDY_UNSTEADY.md) |
| `onset.py ref/map/validate/aggregate` | Hopf-onset map: `docs/ONSET.md`, `docs/results/onset/`, `docs/figures/onset/` | see ONSET.md |
| `unsteady_pilot.py` | pilot cost / shedding check feeding `study_unsteady.py` | not timed |

All study scripts are resumable (solver runs are cached by configuration hash under `runs/`, which is
git-ignored).

## Repository layout

```
src/ufe/        mesh/ (DFG O-grid + Delaunay generator, morphing), fem/ (quadrature, P1/P2 bases,
                isoparametric geometry, assembly), ns/ (Stokes, steady, unsteady, stability), dfg/
                (case config + hash, QoIs, run drivers, checkpoints, cycle detection)
src/uqkit/      model, space, doe, data, study, reduction, surrogates/ (gp, pce, field, linear,
                validation), sensitivity, calibration/ (likelihood, laplace, mcmc, smc, diagnostics, coverage)
src/ufe_uq/     adapter (model.py, fields.py)
tests/          ufe/, uqkit/, integration/, test_independence.py
scripts/        verification, cost, study and onset drivers
docs/           DESIGN, VERIFICATION, STUDY_*, ONSET, BUILD_LOG, verification/, results/, figures/, plans/
telemetry/      build telemetry (LLM usage of the multi-agent build)
runs/           cached solver runs (git-ignored)
```

## Documentation

| file | content |
|---|---|
| `docs/DESIGN.md` | architecture, data contract between the packages, numerical choices and reasons |
| `docs/VERIFICATION.md` | convergence tables, DFG tables per level, costs, UQ known-answer tests |
| `docs/STUDY_STEADY.md` | steady end-to-end study (designs, CV scores, Sobol, calibration) |
| `docs/STUDY_UNSTEADY.md` | periodic-regime study (written by the G4 task) |
| `docs/ONSET.md` | Hopf-onset map across the parameter box (written by the G4 task) |
| `docs/BUILD_LOG.md` | build chronology: attempts, failures, changes, open issues |
| `docs/plans/WP5-workbench-gui.md` | draft plan for a future workbench GUI (not implemented; out of scope here) |
| `SPEC_HIGH_LEVEL.md` | the brief |

## Ground rules

* Owned numerics: mesh generation, FE spaces and assembly, time stepping, nonlinear solvers, physics, QoIs
  and every UQ method are written in this repository.
* Allowed libraries: `numpy`, `scipy` (sparse, `sparse.linalg` incl. SuperLU and ARPACK, `linalg`,
  `optimize`, `special`, `stats` for marginal distributions, `stats.qmc`, `spatial`), `matplotlib` (figures
  only), `numba` (optional), `pytest`, `ruff`; `scikit-learn` only inside tests as an oracle.
* Forbidden: FE/CFD frameworks, external meshers, UQ libraries.
* Failures are data: every run returns an explicit status; UQ methods drop non-OK rows and report the count.
* Reproducibility: a run is a serialisable config with a hash (`DFGConfig.hash()`); results are deterministic
  given the configuration and seed.

## Threads and campaigns

Dense and sparse kernels use BLAS/OpenMP threads, which oversubscribe the machine when many worker
processes run. For campaigns, export before starting Python:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

`uqkit.study.Study` sets one thread in its pool workers, but code running in the parent process (surrogate
fitting, SMC) still needs these variables (an unprotected build campaign once reached load 31 on 20
threads, see `docs/BUILD_LOG.md`). Measured throughput saturates at about 8 workers (`docs/VERIFICATION.md`).
Scripts using `Study` with `n_workers > 1` need an `if __name__ == "__main__":` guard.

## Workbench

An optional desktop GUI (PySide6) drives the solver and the UQ tools interactively: single case and results,
campaigns, surrogates, calibration, with animated snapshot histories of unsteady runs. Install it with
`uv sync --extra gui` and start it with `uv run uqfe-workbench`. See [docs/WORKBENCH.md](docs/WORKBENCH.md).
