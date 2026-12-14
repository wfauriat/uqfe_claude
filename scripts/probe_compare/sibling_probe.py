"""Run the probe case with the SIBLING solver (../uqfe, branch autom-build), unmodified.

Run with the sibling's own interpreter (both repos name their package `ufe`):
    ../uqfe/.venv/bin/python scripts/probe_compare/sibling_probe.py OUT.npz
Uses only its public API: solve_dfg_unsteady to develop the flow, then chunked continuation through
CheckpointData (the checkpoint carries u_prev, so the chunked run equals one long run), recording
the P2 velocity every `snap_every_steps` steps over `window` seconds plus the per-step C_L history.
"""

import json
import pathlib
import pickle
import sys
import time

import numpy as np
from ufe.geometry import DFGGeometry
from ufe.io import CheckpointData, RunStatus
from ufe.postprocess import p2_subtriangles
from ufe.unsteady import DFGUnsteadyConfig, solve_dfg_unsteady

from ufe.mesh import generate_dfg_mesh

case = json.loads((pathlib.Path(__file__).parent / "case.json").read_text())
out = sys.argv[1]
geom = DFGGeometry(
    cx=case["xc"], cy=case["yc"], rx=case["a"], ry=case["b"], angle=np.deg2rad(case["angle_deg"])
).to_dict()
dt = case["dt_sibling"]
cfg = DFGUnsteadyConfig(
    level=case["sibling_level"],
    U_max=case["U_max"],
    nu=case["nu"],
    dt=dt,
    t_end=case["t_develop"],
    t_stats_start=case["t_develop"] - 2.0,
    geometry=geom,
)
t0 = time.time()
dev_ck = pathlib.Path(out).with_suffix(".developed.pkl")
if dev_ck.exists():
    res = pickle.loads(dev_ck.read_bytes())
else:
    res = solve_dfg_unsteady(cfg).unsteady
    dev_ck.write_bytes(pickle.dumps(res))
print(f"developed to t={res.t:.3f} status={res.status} in {time.time() - t0:.0f}s", flush=True)
frames, times = [], []
state = res
chunk = case["snap_dt"]
n_chunks = int(round(case["window"] / chunk))
for k in range(n_chunks + 1):
    frames.append(np.hypot(state.u, state.v).astype(np.float32))
    times.append(state.t)
    if k == n_chunks:
        break
    ck = CheckpointData(
        t=state.t,
        step=state.step,
        u=state.u,
        v=state.v,
        p=state.p,
        u_prev=state.u_prev,
        v_prev=state.v_prev,
        history=state.history,
        config_hash=state.config_hash,
        dt=dt,
    )
    cfg_k = DFGUnsteadyConfig(**{**cfg.__dict__, "t_end": state.t + chunk})
    state = solve_dfg_unsteady(cfg_k, checkpoint=ck).unsteady
    if state.status != RunStatus.OK:
        raise SystemExit(f"status {state.status} at t={state.t}")
mesh = generate_dfg_mesh(level=case["sibling_level"], geometry=DFGGeometry(**geom))
h = state.history
np.savez_compressed(
    out,
    solver="sibling (uqfe autom-build, gemini swarm)",
    level=case["sibling_level"],
    points=mesh.nodes,
    triangles=p2_subtriangles(mesh),
    speed=np.array(frames),
    t=np.array(times),
    hist_t=np.array(h["t"]),
    hist_cl=np.array(h["cl"]),
    n_tri=mesh.triangles.shape[0],
    wall=time.time() - t0,
)
print(
    f"wrote {out}: {len(frames)} frames, {mesh.triangles.shape[0]} P2 triangles, "
    f"{time.time() - t0:.0f}s"
)
