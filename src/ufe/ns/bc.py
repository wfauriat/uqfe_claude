"""Dirichlet data of the DFG channel problem (Schaefer & Turek 1996).

Parabolic (optionally asymmetric) inflow on ``inflow``, no slip on ``wall`` and ``obstacle``;
``outflow`` carries the natural "do-nothing" condition (no entry in the returned mapping).
"""

from __future__ import annotations

import numpy as np

from ufe.dfg.case import DFGConfig
from ufe.ns.stokes import VectorFn


def _zero(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    z = np.zeros_like(np.asarray(x, dtype=float))
    return z, z.copy()


def dfg_dirichlet(config: DFGConfig) -> dict[str, VectorFn]:
    """tag -> g(x, y) = (u_x, u_y). Order matters at corners: wall/obstacle override inflow."""

    def inflow(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return config.inflow(np.asarray(y, dtype=float)), np.zeros_like(np.asarray(y, dtype=float))

    return {"inflow": inflow, "wall": _zero, "obstacle": _zero}
