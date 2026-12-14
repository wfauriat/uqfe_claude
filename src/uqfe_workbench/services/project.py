"""Project state of a workbench session (pure Python, no Qt).

Tabs read/write the Project; the UI subscribes to change notifications by topic
("case", "run", "space", "design", "dataset", "surrogate", "calibration", "settings").

On disk (``save``/``load``) a project is a directory::

    project.json        settings, case, space, designs, dataset paths, index of runs/objects
    arrays.npz          numpy arrays found inside case/space/designs (referenced from the JSON)
    runs/<id>.json|npz  one ``services.case.RunRecord`` each
    surrogates/*.pkl, calibrations/*.pkl
                        pickled records wrapped as a dict (format, version, uqkit, name, obj);
                        the version tag is checked on load (pickle is only loaded from projects
                        you trust -- like any pickle).

``export_script`` returns a plain-Python script reproducing a campaign / surrogate / calibration
headlessly. Design records (``Project.designs[name]``) are dicts with ``X`` (n x d array) and
``names`` (or ``params_list``), optionally ``level``, ``mode``, ``extra``, ``directory``, ``seed``;
missing entries fall back to ``Project.case``. Surrogate / calibration records may carry a
ready-made ``script`` string, which is returned verbatim; otherwise a generic script is emitted
from the keys documented in :func:`_surrogate_script` / :func:`_calibration_script`.
"""

from __future__ import annotations

import json
import logging
import pickle
import pprint
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from uqfe_workbench.services import case as case_mod
from uqfe_workbench.services.runners import default_n_runners

_log = logging.getLogger("uqfe_workbench.project")
PROJECT_FORMAT = "uqfe-workbench-project"
PROJECT_VERSION = 1
PICKLE_FORMAT = "uqfe-workbench-pickle"
PICKLE_VERSION = 1
TOPICS = ("case", "run", "space", "design", "dataset", "surrogate", "calibration", "settings")


@dataclass
class Settings:
    n_runners: int = 4  # default min(8, physical_cores // 2), set by services.runners
    n_threads: int = 2  # in-process thread-pool cap (fits, samplers)
    default_level: int = 0

    @classmethod
    def defaults(cls) -> Settings:
        """Settings with the runner count at ``runners.default_n_runners()``."""
        return cls(n_runners=default_n_runners())


@dataclass
class Project:
    root: Path | None = None
    settings: Settings = field(default_factory=Settings)
    case: dict[str, Any] = field(default_factory=dict)  # params, level, mode, extra
    runs: dict[str, Any] = field(default_factory=dict)  # run id -> services.case.RunRecord
    space: dict[str, Any] | None = None  # uqkit ParameterSpace.to_dict()
    designs: dict[str, Any] = field(default_factory=dict)  # name -> design record
    datasets: dict[str, str] = field(default_factory=dict)  # name -> Dataset path / Study dir
    surrogates: dict[str, Any] = field(default_factory=dict)  # name -> fitted surrogate record
    calibrations: dict[str, Any] = field(default_factory=dict)  # name -> calibration record
    _subscribers: list[Callable[[str], None]] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    # -- change notification ---------------------------------------------------------------
    def subscribe(self, callback: Callable[[str], None]) -> None:
        """Register ``callback(topic)``; called synchronously by :meth:`notify`."""
        if callback not in self._subscribers:
            self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[str], None]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)

    def notify(self, topic: str) -> None:
        """Tell subscribers that ``topic`` changed (a failing subscriber never breaks others)."""
        for cb in list(self._subscribers):
            try:
                cb(topic)
            except Exception:  # noqa: BLE001
                _log.exception("project subscriber failed for topic %r", topic)

    # -- persistence -----------------------------------------------------------------------
    def save(self, root: str | Path | None = None) -> Path:
        """Write the project directory (created if needed) and return it."""
        if root is not None:
            self.root = Path(root)
        if self.root is None:
            raise ValueError("no project directory given")
        d = Path(self.root)
        d.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        runs_dir = d / "runs"
        run_ids = []
        for rid, rec in self.runs.items():
            rec.save(runs_dir, _safe(rid))
            run_ids.append(rid)
        objs = {}
        for kind, store in (("surrogates", self.surrogates), ("calibrations", self.calibrations)):
            objs[kind] = {}
            for name, obj in store.items():
                fname = f"{_safe(name)}.pkl"
                (d / kind).mkdir(exist_ok=True)
                with open(d / kind / fname, "wb") as f:
                    pickle.dump(_wrap(name, obj), f, protocol=pickle.HIGHEST_PROTOCOL)
                objs[kind][name] = fname
        meta = {
            "format": PROJECT_FORMAT, "version": PROJECT_VERSION,
            "settings": asdict(self.settings),
            "case": _encode(self.case, arrays), "space": _encode(self.space, arrays),
            "designs": _encode(self.designs, arrays), "datasets": dict(self.datasets),
            "runs": run_ids, "objects": objs,
        }  # fmt: skip
        (d / "project.json").write_text(json.dumps(meta, indent=1))
        np.savez_compressed(d / "arrays.npz", **arrays)
        _log.info("project saved to %s", d)
        return d

    @classmethod
    def load(cls, root: str | Path) -> Project:
        d = Path(root)
        meta = json.loads((d / "project.json").read_text())
        if meta.get("format") != PROJECT_FORMAT or int(meta.get("version", 0)) > PROJECT_VERSION:
            raise ValueError(f"{d} is not a supported workbench project")
        arrays: dict[str, np.ndarray] = {}
        if (d / "arrays.npz").exists():
            with np.load(d / "arrays.npz") as z:
                arrays = {k: np.array(z[k]) for k in z.files}
        proj = cls(
            root=d,
            settings=Settings(**{
                k: v for k, v in meta.get("settings", {}).items() if k in asdict(Settings())
            }),
            case=_decode(meta.get("case", {}), arrays),
            space=_decode(meta.get("space"), arrays),
            designs=_decode(meta.get("designs", {}), arrays),
            datasets=dict(meta.get("datasets", {})),
        )  # fmt: skip
        for rid in meta.get("runs", []):
            proj.runs[rid] = case_mod.RunRecord.load(d / "runs", _safe(rid))
        for kind, store in (("surrogates", proj.surrogates), ("calibrations", proj.calibrations)):
            for name, fname in meta.get("objects", {}).get(kind, {}).items():
                with open(d / kind / fname, "rb") as f:
                    store[name] = _unwrap(pickle.load(f))  # noqa: S301 - trusted project files
        return proj

    # -- export ----------------------------------------------------------------------------
    def export_script(self, kind: str, name: str) -> str:
        """Plain Python script reproducing a campaign / surrogate / calibration headlessly."""
        if kind == "campaign":
            return _campaign_script(self, name)
        if kind == "surrogate":
            return _surrogate_script(self, name)
        if kind == "calibration":
            return _calibration_script(self, name)
        raise ValueError(f"unknown kind {kind!r}: use 'campaign', 'surrogate' or 'calibration'")


# --------------------------------------------------------------------------------------------
# JSON + npz encoding of nested dicts
# --------------------------------------------------------------------------------------------
def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)) or "_"


def _encode(obj: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(obj, dict):
        return {str(k): _encode(v, arrays) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode(v, arrays) for v in obj]
    if isinstance(obj, np.ndarray):
        key = f"a{len(arrays)}"
        arrays[key] = obj
        return {"__ndarray__": key}
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    _log.warning("project: stored %s as text", type(obj).__name__)
    return str(obj)


def _decode(obj: Any, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(obj, dict):
        if set(obj) == {"__ndarray__"}:
            return arrays[obj["__ndarray__"]]
        return {k: _decode(v, arrays) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v, arrays) for v in obj]
    return obj


def _uqkit_version() -> str:
    try:
        import uqkit

        return str(getattr(uqkit, "__version__", "unknown"))
    except ImportError:  # pragma: no cover
        return "unavailable"


def _wrap(name: str, obj: Any) -> dict[str, Any]:
    return {"format": PICKLE_FORMAT, "version": PICKLE_VERSION, "uqkit": _uqkit_version(),
            "name": name, "obj": obj}  # fmt: skip


def _unwrap(d: Any) -> Any:
    if not isinstance(d, dict) or d.get("format") != PICKLE_FORMAT:
        raise ValueError("not a workbench pickle")
    if int(d.get("version", 0)) != PICKLE_VERSION:
        raise ValueError(
            f"unsupported pickle version {d.get('version')} (expected {PICKLE_VERSION})"
        )
    if d.get("uqkit") != _uqkit_version():
        _log.warning("object %r was pickled with uqkit %s", d.get("name"), d.get("uqkit"))
    return d["obj"]


# --------------------------------------------------------------------------------------------
# script export
# --------------------------------------------------------------------------------------------
def _pp(obj: Any) -> str:
    return pprint.pformat(obj, width=96, sort_dicts=False)


def _campaign_script(proj: Project, name: str) -> str:
    if name not in proj.designs:
        raise KeyError(f"no design named {name!r}")
    d = proj.designs[name]
    if "params_list" in d:
        plist = [{k: float(v) for k, v in p.items()} for p in d["params_list"]]
    else:
        names = list(d["names"])
        plist = [
            {n: float(x) for n, x in zip(names, row, strict=True)} for row in np.asarray(d["X"])
        ]
    c = proj.case
    level = int(d.get("level", c.get("level", 0)))
    mode = str(d.get("mode", c.get("mode", "steady")))
    extra = dict(d.get("extra", c.get("extra", {})) or {})
    base = {k: float(v) for k, v in (c.get("params") or {}).items() if k not in plist[0]}
    directory = str(d.get("directory") or proj.datasets.get(name) or f"study_{_safe(name)}")
    model_id = case_mod.campaign_model_id(mode, level, extra)
    seed = d.get("seed")
    return f'''#!/usr/bin/env python3
"""Campaign {name!r}: {len(plist)} runs of the DFG cylinder case ({mode}, level {level}).

Generated by uqfe_workbench (design seed: {seed}). Resumable: runs already stored in DIRECTORY/runs
are skipped. Result: a uqkit Dataset saved next to the study.
"""

import numpy as np

from ufe.dfg.case import DFGConfig
from ufe_uq import CylinderModel
from uqkit.space import Parameter, ParameterSpace, Uniform
from uqkit.study import Study

LEVEL = {level}
MODE = {mode!r}
EXTRA = {_pp(extra)}
FIXED = {_pp(base)}  # case parameters not varied by the design (ignored by the runs below)
DIRECTORY = {directory!r}
N_WORKERS = {int(proj.settings.n_runners)}
POINTS = {_pp(plist)}


def main() -> None:
    names = list(POINTS[0])
    X = np.array([[p[n] for n in names] for p in POINTS])
    space = ParameterSpace([Parameter(n, Uniform(-1e9, 1e9)) for n in names])
    model = CylinderModel(level=LEVEL, mode=MODE, base=DFGConfig(extra=EXTRA))
    study = Study(model, space, DIRECTORY, model_id={model_id!r})
    ds = study.run(X, n_workers=N_WORKERS)
    print(ds.summary())
    ds.save(DIRECTORY + "/dataset")


if __name__ == "__main__":
    main()
'''


def _surrogate_script(proj: Project, name: str) -> str:
    """Record keys used: ``script`` (verbatim), else ``dataset`` (path), ``inputs``, ``output``
    (scalar name), ``kernel``, ``ard``, ``mean``, ``noise``, ``n_restarts``, ``seed``."""
    if name not in proj.surrogates:
        raise KeyError(f"no surrogate named {name!r}")
    r = proj.surrogates[name]
    r = r if isinstance(r, dict) else getattr(r, "__dict__", {})
    if isinstance(r.get("script"), str):
        return r["script"]
    ds = str(r.get("dataset", "") or next(iter(proj.datasets.values()), ""))
    return f'''#!/usr/bin/env python3
"""Surrogate {name!r}: Gaussian-process fit of one scalar output and a 5-fold CV check.

Generated by uqfe_workbench. Seed: {r.get("seed", 0)}.
"""

import numpy as np

from uqkit.data import Dataset
from uqkit.surrogates import GaussianProcess, cross_validate

DATASET = {ds!r}  # path given to Dataset.save (without suffix)
OUTPUT = {r.get("output")!r}  # scalar name; None = first scalar
INPUTS = {r.get("inputs")!r}  # parameter names; None = all


def main() -> None:
    ds = Dataset.load(DATASET)
    ok = ds.ok_mask
    cols = [ds.param_names.index(n) for n in INPUTS] if INPUTS else list(range(len(ds.param_names)))
    out = OUTPUT or sorted(ds.scalars)[0]
    X, y = ds.X[ok][:, cols], ds.scalars[out][ok]
    gp = GaussianProcess(kernel={r.get("kernel", "matern52")!r}, ard={bool(r.get("ard", True))},
                         mean={r.get("mean", "constant")!r}, noise={r.get("noise", "fit")!r},
                         n_restarts={int(r.get("n_restarts", 5))}, seed={int(r.get("seed", 0))})
    gp.fit(X, y)
    print("fitted GP for", out, "on", len(y), "runs")
    factory = lambda: GaussianProcess(kernel={r.get("kernel", "matern52")!r})  # noqa: E731
    print(cross_validate(factory, X, y, k=5))
    mid = X.mean(axis=0, keepdims=True)
    print("prediction at the data mean:", gp.predict(mid, return_std=True))
    np.save("surrogate_{_safe(name)}_check.npy", np.asarray(gp.predict(X)))


if __name__ == "__main__":
    main()
'''


def _calibration_script(proj: Project, name: str) -> str:
    """Record keys used: ``script`` (verbatim); otherwise a script that reloads and prints the
    stored settings/observations (engine code is supplied by the Calibration tab via ``script``)."""
    if name not in proj.calibrations:
        raise KeyError(f"no calibration named {name!r}")
    r = proj.calibrations[name]
    r = r if isinstance(r, dict) else getattr(r, "__dict__", {})
    if isinstance(r.get("script"), str):
        return r["script"]
    keep = {
        k: v for k, v in r.items() if isinstance(v, (str, int, float, bool, list, dict, type(None)))
    }
    return f'''#!/usr/bin/env python3
"""Calibration {name!r}: stored settings of the run (no engine script was recorded).

Generated by uqfe_workbench. Re-implement with ``uqkit.calibration`` (laplace / mcmc / smc) using
these settings; seeds are recorded for reproducibility.
"""

SETTINGS = {_pp(keep)}


def main() -> None:
    for k, v in SETTINGS.items():
        print(f"{{k}}: {{v}}")


if __name__ == "__main__":
    main()
'''
