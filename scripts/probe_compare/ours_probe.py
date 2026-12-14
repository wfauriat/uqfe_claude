"""Run the probe case with THIS repository's solver (uqfe_claude), unmodified.

    uv run python scripts/probe_compare/ours_probe.py OUT.npz
Drives the public building blocks exactly as ufe.dfg.unsteady.run_unsteady does (mesh, P2/P1 spaces,
DFG Dirichlet data, Stokes start, BDF2 UnsteadyNS stepper, volume-form forces), but with a fixed end
time: develop to `t_develop`, then record the P2 speed |u| every `snap_every_steps` steps over
`window` seconds, plus the per-step C_L history.
"""

import json
import pathlib
import sys
import time

import numpy as np

from ufe.dfg import qoi
from ufe.dfg.case import DFGConfig
from ufe.fem.space import P1Space, P2Space
from ufe.mesh.dfg import make_dfg_mesh
from ufe.ns.bc import dfg_dirichlet
from ufe.ns.stokes import solve_stokes
from ufe.ns.unsteady import UnsteadyNS

case = json.loads((pathlib.Path(__file__).parent / "case.json").read_text())
out = sys.argv[1]
dt = case["dt_ours"]
cfg = DFGConfig(
    level=case["ours_level"],
    U_max=case["U_max"],
    nu=case["nu"],
    xc=case["xc"],
    yc=case["yc"],
    a=case["a"],
    b=case["b"],
    angle=float(np.deg2rad(case["angle_deg"])),
    mode="unsteady",
    dt=dt,
)
t0 = time.time()
mesh = make_dfg_mesh(cfg.level, cfg.geometry())
V = P2Space(mesh)
Q = P1Space(V)
N = V.ndofs
bc0 = dfg_dirichlet(cfg)
bc = {tag: (lambda x, y, t, f=f: f(x, y)) for tag, f in bc0.items()}
ns = UnsteadyNS(V, Q, cfg.nu, dt, bc, u_bound=10.0 * cfg.U_max)
force = qoi.ForceEvaluator(V, Q, cfg.nu)
sol = solve_stokes(mesh, cfg.nu, {k: (lambda x, y, f=f: f(x, y)) for k, f in bc0.items()})
s = ns.initial_state(sol.u.copy(), sol.p)
scale = 2.0 / (cfg.U_mean**2 * cfg.D)
n_dev = int(round(case["t_develop"] / dt))
n_win = int(round(case["window"] / dt))
every = int(round(case["snap_dt"] / dt))
ht, hcl, frames, times = [], [], [], []
for k in range(n_dev + n_win + 1):
    if k >= n_dev and (k - n_dev) % every == 0:
        frames.append(np.hypot(s.u[:N], s.u[N:]).astype(np.float32))
        times.append(s.t)
    if k == n_dev + n_win:
        break
    old = s
    s = ns.step(old)
    dudt = (s.u - old.u) / dt if old.step == 0 else (1.5 * s.u - 2.0 * old.u + 0.5 * old.uprev) / dt
    ht.append(s.t)
    hcl.append(scale * force.forces(s.u, s.p, dudt)[1])
    if k % 400 == 0:
        print(f"t={s.t:.2f} C_L={hcl[-1]:+.3f} {time.time() - t0:.0f}s", flush=True)
# P2 sub-triangulation (vertices + edge nodes, curved obstacle edges included)
dofs = (
    V.dofs
)  # (nt, 6): 3 vertices then 3 edge nodes; edge j is opposite... find midpoints by geometry
tri = dofs
nodes = V.nodes
sub = []
for i, j in ((0, 1), (1, 2), (2, 0)):
    mid = 0.5 * (nodes[tri[:, i]] + nodes[tri[:, j]])
    d = np.stack([np.linalg.norm(nodes[tri[:, 3 + m]] - mid, axis=1) for m in range(3)], axis=1)
    sub.append(tri[np.arange(len(tri)), 3 + d.argmin(axis=1)])
m01, m12, m20 = sub
v0, v1, v2 = tri[:, 0], tri[:, 1], tri[:, 2]
subtri = np.concatenate(
    [np.column_stack(c) for c in ((v0, m01, m20), (m01, v1, m12), (m20, m12, v2), (m01, m12, m20))]
)
np.savez_compressed(
    out,
    solver="this build (uqfe_claude, Claude swarm)",
    level=str(cfg.level),
    points=nodes,
    triangles=subtri,
    speed=np.array(frames),
    t=np.array(times),
    hist_t=np.array(ht),
    hist_cl=np.array(hcl),
    n_tri=len(tri),
    wall=time.time() - t0,
)
print(f"wrote {out}: {len(frames)} frames, {len(tri)} P2 triangles, {time.time() - t0:.0f}s")
