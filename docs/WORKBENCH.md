# UQFE Workbench (desktop GUI)

A PySide6 desktop front end to the `ufe` solver and the `uqkit` UQ library: run a single case and inspect
it, design and run a campaign, fit and validate surrogates, calibrate against observations. It adds no
numerics of its own; every computation goes through the public APIs of `ufe`, `ufe_uq` and `uqkit`.
Work-package spec: `docs/plans/WP5-workbench-gui.md`. The optimisation tab is deferred (phase 2).

## Install and launch

```bash
uv sync --extra gui          # PySide6 is an optional extra; the core packages never import Qt
uv run uqfe-workbench        # or: uv run python -m uqfe_workbench
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # recommended in the shell that launches it
```

Without the extra, `uqfe-workbench` prints a clear message instead of failing with an import error.
GUI tests are marked `gui` and run offscreen: `QT_QPA_PLATFORM=offscreen uv run pytest tests/workbench`.

## Layering

```
ufe, uqkit, ufe_uq          never import Qt nor uqfe_workbench
      ^
uqfe_workbench.services     pure Python, NO Qt; the only workbench code importing ufe/uqkit/ufe_uq
      ^
uqfe_workbench.ui           PySide6 widgets and tabs; imports services only
```

`services` exposes dataclasses, numpy arrays and plain callbacks (`services/runners.py` process pool,
`case.py`, `results.py`, `campaign.py`, `surrogates.py`, `calibration.py`, `project.py`, and pure
matplotlib plotting functions in `services/plotting/`). `ui` wraps calls in jobs (`ui/jobs.py`: a
`QThreadPool` for short jobs, the runner pool for solver runs) and embeds the figures with
`FigureCanvasQTAgg`. The rules are enforced by `tests/test_independence.py`.

## Tabs

### Case
![Case tab](figures/workbench/case.png)

Pick a preset (DFG 2D-1, DFG 2D-2), edit the parameters (Re and the mean velocity update live), the mode
(steady or unsteady) and the mesh level. The preview shows the channel, the obstacle, the inflow profile and
optionally the morphed mesh. Invalid geometry disables Run. A regime hint (steady, near onset, shedding)
comes from the onset map. `Solver options` takes a Python-literal `config.extra`. In unsteady mode,
`Record snapshots` (mode `period` or `uniform`, n frames, default period with 48) stores field frames for the
animation. Run starts the job; a live C_L(t) plot shows the progress of an unsteady run, and the Results tab
opens when it ends.

### Results
![Results tab](figures/workbench/results.png)

Field maps (speed, u_x, u_y, pressure, vorticity; mean, RMS and first harmonic for unsteady runs) on the
refined P1 sub-triangulation of the P2 mesh, with colour map, symmetric or auto limits, zoom presets, isolines,
streamlines and mesh overlay. `Forces` shows C_D, C_L (steady) or the histories and spectrum (unsteady), the
QoI table colours DFG reference checks, `Profile` plots a field along a line (typed or two clicks on the map),
and the buttons export PNG/SVG, CSV and npz. Failed runs show their status instead of values.

![Forces and QoIs](figures/workbench/results_qoi_forces.png)

#### Animation of snapshot histories
![Animation player](figures/workbench/results_animation.png)

For an unsteady run recorded with `Record snapshots` the `Animation` sub-tab holds a player: Play/Pause, a
frame slider, 5-30 fps, Loop, a time label and a field selector (speed, u_x, u_y, p, vorticity). `period`
mode stores n phase-aligned frames over the last measured period (a seamless loop; it needs the periodic
window to have been found); `uniform` stores n frames over the whole run (development from rest). Frames are
float32 (`RunResult.info["snapshots"]`, opt-in through `config.extra["snapshots"]`; runs without it are
bit-identical, and the buffer is part of the checkpoints).

For low latency all frames of the chosen field are computed once, vectorised, in a background thread (the
vorticity projection is one sparse product and one batched solve for the whole stack). Playing then only calls
`set_array` on a single Gouraud `tripcolor` artist with fixed colour limits and a frozen layout, with no
contouring per frame; isolines are off. A frame update plus an Agg repaint takes about 30 ms on level 0 (measured unloaded)
(`tests/workbench/test_snapshots.py` asserts < 50 ms; the `set_array` part alone is under 5 ms). `Export
GIF/MP4` writes the frames with matplotlib's `PillowWriter` (MP4 only if `ffmpeg` is on the PATH).

### Campaign
![Campaign design](figures/workbench/campaign_design.png)

Edit the parameter space (distribution, role, unit; validated against the geometry box and the onset map; load
and save as JSON), generate a design (MC, LHS, Sobol, Saltelli, Morris; n, seed) with a cost estimate, and
preview it as a pair plot. The run panel takes a Study directory and a runner cap, with Start, Pause, Resume
(finished runs are kept on disk, so a resumed campaign skips them) and Cancel. The dataset browser opens any
Study directory or saved dataset, filters by status and plots inputs against scalars.

![Campaign run](figures/workbench/campaign_run.png)

### Surrogates
![Surrogates tab](figures/workbench/surrogates.png)

Fit GP, PCE, linear, quadratic or mean models for scalar outputs and weighted-POD field surrogates, with k-fold
or test-set validation (Q2, RMSE, coverage, parity and residual plots, learning curve), a predictor with
sliders, and sensitivity (Sobol on the surrogate, Morris from a dataset, per-node Sobol maps). `Save into
Project` stores a record in `project.surrogates[name]`: a dict with `model` (predictor with
`predict(X, return_std)`; X columns in `inputs` order, one output column per entry of `outputs`), `kind`
(scalar or field), `inputs`, `outputs`, `level`, `coords` (field node coordinates), `settings`, `seed`,
`dataset`, `spec` and `script`. The Calibration tab reads exactly this record.

### Calibration
![Calibration tab](figures/workbench/calibration.png)

Enter or load observations (or generate synthetic ones, flagged as an inverse crime when they come from the
surrogate itself), choose which parameters to calibrate and the surrogate and output column for each
observable, optionally add discretisation-bias terms, then run Laplace, Metropolis, an ensemble sampler or SMC
in the background (cancellable, with progress). Views: traces, corner plot, diagnostics (R-hat, ESS), posterior
predictive, a field map with a field surrogate, and a coverage experiment.

## Runners and resources

* The number of runners (worker processes for solver runs and campaigns) is set in Preferences, default
  `min(8, physical_cores // 2)`, and per campaign with a spin box that warns above the physical core count.
  A change takes effect at the next scheduling point: the pool drains and re-creates, completed runs are kept.
* Each worker uses one BLAS/OpenMP thread. A separate cap sets the in-process thread pool (fits, sampling).
  Export `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` before launching, since code in the GUI process (surrogate
  fits, SMC) otherwise oversubscribes the machine.
* Memory guard: the RSS per worker is estimated from a pilot run and a warning appears if workers x RSS exceed
  70 % of the available RAM. Level 0 steady runs take about 2.5 s; throughput saturates around 8 workers.

## Operations log

The dock at the bottom is read-only: a table of jobs and workers (id, kind, status, progress, elapsed time and
ETA, PID, current config hash, per-worker CPU and RSS read from `/proc`) and a log stream (Python `logging`
records from services and from the workers) with a level filter, search and `Save log...`. There is no console
and no code execution from the GUI.

## Projects and script export

File > Save writes a project directory: `project.json` (case, space, designs, dataset paths, settings),
`arrays.npz`, one JSON+npz pair per run, and version-tagged pickles for surrogates and calibrations (load only
projects you wrote yourself). File > Export script writes a plain Python script reproducing a campaign
(`CylinderModel` through `Study`), a surrogate (refit from the dataset path with the recorded settings and
seed) or a calibration (refits the surrogates, rebuilds the model and reruns the engine with the recorded
settings and seed). Every run shows its config hash and every design or fit records its seed.

## Screenshots

`scripts/workbench_screenshots.py` rebuilds all figures here offscreen from tiny real data (a level-0 steady
run, a 4-run campaign, a GP on a synthetic dataset, Laplace plus a short MCMC, an unsteady level-0 run with
snapshots):

```bash
OMP_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen uv run python scripts/workbench_screenshots.py
```

The animation screenshot uses relaxed periodicity tolerances so that the run finishes in seconds; its period
is not the benchmark value.

## Known limitations

* The optimisation tab is deferred.
* `period` snapshots exist only once the periodic window has been detected (a capped or non-periodic run
  gives none; use `uniform`). Snapshots of campaign runs are not recorded.
* Snapshot frames are held in memory (n x (2 N_P2 + N_P1) float32, about 3 MB per 48 frames at level 0).
* Surrogate inputs must be parameters of the project space for calibration; PCE assumes uniform marginals on
  the training box.
* Pickled project objects are version-tagged but not portable across `uqkit` versions (a warning is logged).
* Offscreen screenshots use the default Qt style; appearance differs slightly on a real display.
