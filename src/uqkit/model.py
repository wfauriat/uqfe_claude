"""Data contract between a simulator and uqkit (frozen contract, see docs/DESIGN.md).

uqkit knows nothing about any solver: a *model* is any picklable callable taking a dict of
physical parameter values and returning a :class:`ModelResult`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Protocol, runtime_checkable

import numpy as np


class Status(IntEnum):
    """Run status. Anything other than OK means the outputs must not be used."""

    OK = 0
    DIVERGED = 1  # e.g. time-step blow-up
    NOT_CONVERGED = 2  # nonlinear / statistics not converged
    INVALID_INPUT = 3  # e.g. geometrically invalid mesh
    TIMEOUT = 4
    ERROR = 5  # unexpected exception


@dataclass
class ModelResult:
    status: Status
    scalars: dict[str, float] = field(default_factory=dict)
    fields: dict[str, np.ndarray] = field(default_factory=dict)  # each a 1-D array, fixed length
    info: dict[str, Any] = field(default_factory=dict)  # free metadata (cost, hashes, messages)

    @property
    def ok(self) -> bool:
        return self.status == Status.OK


@runtime_checkable
class Model(Protocol):
    def __call__(self, params: dict[str, float]) -> ModelResult: ...


@runtime_checkable
class FieldModel(Model, Protocol):
    def field_weights(self, name: str) -> Any:
        """Symmetric positive (semi-)definite weight matrix (scipy sparse or ndarray) defining the
        inner product of field ``name``: <a, b> = a^T W b (e.g. the FE mass matrix)."""
        ...
