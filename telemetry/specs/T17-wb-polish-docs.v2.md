[Re-spec v2 of T17-wb-polish-docs, delivered by SendMessage mid-run; user request]
ADD a feature: animated snapshot history of fields in the Results tab for unsteady runs, with low latency.
Do it after (or interleaved with) your current items; it takes priority over the test-runtime trimming.

Back-end (plain Python, GUI-agnostic, defaults unchanged; you MAY edit `src/ufe/dfg/unsteady.py` and
`src/ufe_uq/model.py` for this only, with appended tests in `tests/ufe/test_dfg_unsteady.py`):
- `config.extra["snapshots"] = {"mode": "period" | "uniform", "n": int, "dtype": "float32"}`, absent = off.
  - "period": n frames evenly spaced in phase over the LAST measured period (phase-aligned loop that animates
    seamlessly; n is capped by steps per period, ~66 at dt = 1/200).
  - "uniform": n frames evenly spaced over the whole run (development of shedding from rest).
  - Store u (both components) and p at the frame steps, as float32, n ≤ 200; return them in
    `RunResult.info["snapshots"] = {"t": (n,), "u": (n, 2·N_P2), "p": (n, N_P1), "mode": ...}` and pass them
    through `CylinderModel` → `ModelResult.info` only when requested.
  - The snapshot buffer must be included in checkpoints, so that the restart bit-identity test stays green.
    Runs without the option must stay bit-identical, and existing tests must pass.
- Safety: worker T11 may still be using `run_unsteady` from running processes. Write the edited module
  atomically (write a temp file in the same directory, then os.replace) so that no half-written source is
  ever imported.

Workbench:
- `services`: RunRecord carries the snapshots. `results.snapshot_frames(record, field)` returns
  (t, frames (n, n_nodes_refined)) for speed, u_x, u_y, p and vorticity, computed vectorised for all frames at
  once (e.g. the vorticity projection applied as one sparse product to the stacked frames). It also returns
  fixed colour limits over all frames (symmetric for vorticity / u_y).
- Plot: build ONE artist once (e.g. `tripcolor(..., shading="gouraud")` on the refined triangulation) and update it
  per frame with `set_array`, then `canvas.draw_idle()`. Use no tricontourf per frame; isolines are off while
  playing. Target < 50 ms per frame update on level 0 (measure it in a test, offscreen) and precompute frames in a
  background thread when the field changes.
- Results tab: a player bar (Play/Pause, frame slider, fps spin box 5–30, loop, time label t = …) and the field
  selector. Export animation to GIF (matplotlib PillowWriter; Pillow 10.2 is available) and MP4 only if ffmpeg is
  on PATH.
- Case tab: "Record snapshots" checkbox with mode (period/uniform) and n (default period, 48 frames); unsteady
  mode only.
- Docs: a short section in WORKBENCH.md plus one screenshot of the player.
Tests: snapshot count and times (period mode spans one period, uniform mode spans the run) on a short level-0
unsteady run (cap t_end, or use a small mesh); default-off bit-identity; checkpoint/restart with snapshots;
frame update latency; player widget builds, steps frames and loops.
