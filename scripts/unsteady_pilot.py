# ruff: noqa: E402
"""Pilot: cost / shedding check of unsteady level-0 runs (helper for study_unsteady)."""

import json
import os
import time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
from concurrent.futures import ProcessPoolExecutor

from ufe.dfg.case import DFGConfig
from ufe_uq import CylinderModel


def one(args):
    p, extra = args
    m = CylinderModel(level=0, mode="unsteady", base=DFGConfig(extra=extra), fields=("u_rms",))
    t0 = time.time()
    r = m(p)
    s = dict(r.scalars)
    s.update(
        status=int(r.status),
        wall=time.time() - t0,
        t_final=r.info.get("t_final"),
        n_steps=r.info.get("n_steps"),
        dt=r.info.get("dt"),
        msg=r.info.get("message"),
    )
    return p, extra, s


if __name__ == "__main__":
    P = lambda Re, r, yc=0.2, a=0.0: dict(Re=Re, radius=r, yc=yc, inflow_asym=a)
    E = {"perturb": 0.05}
    jobs = [
        (P(70, 0.04), E),
        (P(80, 0.04), E),
        (P(90, 0.04), E),
        (P(100, 0.05), E),
        (P(140, 0.06), E),
        (P(140, 0.04, 0.18, -0.2), E),
        (P(80, 0.06, 0.22, 0.2), E),
        (P(80, 0.04), {}),
    ]
    with ProcessPoolExecutor(8) as ex:
        for p, e, s in ex.map(one, jobs):
            print(
                json.dumps(
                    dict(
                        p=p,
                        e=e,
                        s={k: (round(v, 5) if isinstance(v, float) else v) for k, v in s.items()},
                    )
                ),
                flush=True,
            )
