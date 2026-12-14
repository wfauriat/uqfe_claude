"""Dataset container: inputs, run status, scalar outputs and field outputs.

Non-OK rows keep their status but store NaN outputs, so downstream methods can mask them.
Persistence: ``<path>.npz`` (arrays) plus ``<path>.json`` sidecar (names, run ids, info).
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .hashing import to_jsonable
from .model import ModelResult, Status
from .space import ParameterSpace


@dataclass
class Dataset:
    param_names: list[str]
    X: np.ndarray  # (n, d)
    status: np.ndarray  # (n,) int
    scalars: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (n,)
    fields: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (n, m)
    run_ids: list[str] = field(default_factory=list)
    info: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = len(self.X)
        self.X = np.asarray(self.X, float).reshape(n, len(self.param_names))
        self.status = np.asarray(self.status, int)
        if not self.run_ids:
            self.run_ids = [""] * n
        if not self.info:
            self.info = [{} for _ in range(n)]

    def __len__(self) -> int:
        return len(self.X)

    @property
    def ok_mask(self) -> np.ndarray:
        return self.status == int(Status.OK)

    @classmethod
    def from_results(
        cls,
        space_or_names: ParameterSpace | list[str],
        X: np.ndarray,
        results: list[ModelResult],
        run_ids: list[str] | None = None,
    ) -> Dataset:
        names = (
            space_or_names.names
            if isinstance(space_or_names, ParameterSpace)
            else list(space_or_names)
        )
        n = len(results)
        X = np.asarray(X, float).reshape(n, len(names))
        skeys = sorted({k for r in results if r.ok for k in r.scalars})
        fdim: dict[str, int] = {}
        for r in results:
            if r.ok:
                for k, v in r.fields.items():
                    fdim.setdefault(k, int(np.size(v)))
        scalars = {k: np.full(n, np.nan) for k in skeys}
        fields = {k: np.full((n, m), np.nan) for k, m in fdim.items()}
        for i, r in enumerate(results):
            if not r.ok:
                continue
            for k, v in r.scalars.items():
                scalars[k][i] = v
            for k, v in r.fields.items():
                fields[k][i] = np.asarray(v, float).ravel()
        return cls(
            names,
            X,
            np.array([int(r.status) for r in results], int),
            scalars,
            fields,
            list(run_ids) if run_ids else [],
            [dict(r.info) for r in results],
        )

    def subset(self, mask: np.ndarray) -> Dataset:
        idx = np.asarray(mask)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        return Dataset(
            list(self.param_names),
            self.X[idx],
            self.status[idx],
            {k: v[idx] for k, v in self.scalars.items()},
            {k: v[idx] for k, v in self.fields.items()},
            [self.run_ids[i] for i in idx],
            [self.info[i] for i in idx],
        )

    def ok(self) -> Dataset:
        return self.subset(self.ok_mask)

    @staticmethod
    def concat(parts: list[Dataset]) -> Dataset:
        first = parts[0]
        if any(p.param_names != first.param_names for p in parts):
            raise ValueError("param_names differ")
        sk = sorted({k for p in parts for k in p.scalars})
        fk = sorted({k for p in parts for k in p.fields})
        scalars = {
            k: np.concatenate([p.scalars.get(k, np.full(len(p), np.nan)) for p in parts])
            for k in sk
        }
        fields = {}
        for k in fk:
            m = next(p.fields[k].shape[1] for p in parts if k in p.fields)
            fields[k] = np.concatenate(
                [p.fields.get(k, np.full((len(p), m), np.nan)) for p in parts]
            )
        return Dataset(
            list(first.param_names),
            np.concatenate([p.X for p in parts]),
            np.concatenate([p.status for p in parts]),
            scalars,
            fields,
            [r for p in parts for r in p.run_ids],
            [i for p in parts for i in p.info],
        )

    def summary(self) -> dict[str, int]:
        """Counts per status name (plus ``total``)."""
        c = Counter(Status(int(s)).name for s in self.status)
        return {"total": len(self), **dict(c)}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"X": self.X, "status": self.status}
        arrays.update({f"s__{k}": v for k, v in self.scalars.items()})
        arrays.update({f"f__{k}": v for k, v in self.fields.items()})
        np.savez(path.with_suffix(".npz"), **arrays)
        meta = {
            "param_names": self.param_names,
            "scalars": list(self.scalars),
            "fields": list(self.fields),
            "run_ids": self.run_ids,
            "info": to_jsonable(self.info),
        }
        path.with_suffix(".json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> Dataset:
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        with np.load(path.with_suffix(".npz")) as z:
            return cls(
                meta["param_names"],
                z["X"],
                z["status"],
                {k: z[f"s__{k}"] for k in meta["scalars"]},
                {k: z[f"f__{k}"] for k in meta["fields"]},
                meta["run_ids"],
                meta["info"],
            )
