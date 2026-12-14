"""Parametrised DFG case configuration, run identity and run status (frozen contract, G2).

Reference: Schäfer & Turek (1996), "Benchmark computations of laminar flow around a cylinder",
Notes Numer. Fluid Mech. 52, 547-566; FEATFLOW benchmark pages (TU Dortmund). Re = Ū D / ν with the
*mean* inflow velocity Ū = 2 U_max / 3 and D the cylinder diameter (0.1).

Inflow profile with asymmetry α (|α| < 1, flux-preserving):
    u(y) = U_max · 4 s (1 − s) · (1 + α (2 s − 1)),  s = y / H,  v = 0.
The term 4s(1-s)(2s-1) integrates to zero, so Ū and Re do not depend on α.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import numpy as np

from ufe.mesh.dfg import ObstacleGeometry

H = 0.41
L = 2.2
D_REF = 0.1


class RunStatus(IntEnum):
    """Same integer codes as uqkit.model.Status (mapped by the adapter; ufe never imports uqkit)."""

    OK = 0
    DIVERGED = 1  # time-step blow-up / NaN / velocity bound exceeded
    NOT_CONVERGED = 2  # nonlinear solver or periodic statistics not converged
    INVALID_INPUT = 3  # invalid geometry (MeshInvalidError) or parameters
    TIMEOUT = 4
    ERROR = 5


@dataclass(frozen=True)
class DFGConfig:
    """Complete, serialisable description of one run. Defaults = DFG 2D-1 on level 0."""

    level: int = 0
    U_max: float = 0.3
    nu: float = 1e-3
    inflow_asym: float = 0.0
    # obstacle geometry (circle of diameter 0.1 at (0.2, 0.2) by default)
    xc: float = 0.2
    yc: float = 0.2
    a: float = 0.05
    b: float = 0.05
    angle: float = 0.0
    # mode and time stepping
    mode: str = "steady"  # "steady" | "unsteady"
    dt: float = 0.0  # 0 => solver chooses from a CFL-type rule
    t_end: float = 0.0  # 0 => solver chooses (until statistics converge, bounded)
    extra: dict[str, Any] = field(default_factory=dict)  # solver options (tolerances, ...)

    @property
    def U_mean(self) -> float:
        return 2.0 * self.U_max / 3.0

    @property
    def D(self) -> float:
        """Reference length: diameter of the reference circle (kept fixed for coefficients)."""
        return D_REF

    @property
    def Re(self) -> float:
        return self.U_mean * D_REF / self.nu

    def geometry(self) -> ObstacleGeometry:
        return ObstacleGeometry(xc=self.xc, yc=self.yc, a=self.a, b=self.b, angle=self.angle)

    def inflow(self, y: np.ndarray) -> np.ndarray:
        s = np.asarray(y) / H
        return self.U_max * 4.0 * s * (1.0 - s) * (1.0 + self.inflow_asym * (2.0 * s - 1.0))

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DFGConfig:
        return cls(**d)

    def replace(self, **kw: Any) -> DFGConfig:
        return dataclasses.replace(self, **kw)

    def hash(self) -> str:
        """Run identity: sha256 of the canonical JSON of the configuration (first 16 hex)."""
        txt = json.dumps(self.to_dict(), sort_keys=True, default=_jsonable, separators=(",", ":"))
        return hashlib.sha256(txt.encode()).hexdigest()[:16]


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


CASE_2D1 = DFGConfig(U_max=0.3, mode="steady")
CASE_2D2 = DFGConfig(U_max=1.5, mode="unsteady")


@dataclass
class RunResult:
    """Output of one ufe run. Fields are nodal vectors on the (fixed-topology) mesh of `level`."""

    status: RunStatus
    config: DFGConfig
    scalars: dict[str, float] = field(default_factory=dict)
    fields: dict[str, np.ndarray] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)  # wall time, iterations, messages, ...

    @property
    def ok(self) -> bool:
        return self.status == RunStatus.OK
