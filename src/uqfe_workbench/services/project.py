"""Project state of a workbench session: INTERFACE STUB (frozen API, WP5). Pure Python, no Qt.

Tabs read/write the Project; the UI subscribes to change notifications by topic
("case", "run", "space", "design", "dataset", "surrogate", "calibration", "settings").
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Settings:
    n_runners: int = 4  # default min(8, physical_cores // 2), set by services.runners
    n_threads: int = 2  # in-process thread-pool cap (fits, samplers)
    default_level: int = 0


@dataclass
class Project:
    root: Path | None = None
    settings: Settings = field(default_factory=Settings)
    case: dict[str, Any] = field(
        default_factory=dict
    )  # params, level, mode, extra
    runs: dict[str, Any] = field(default_factory=dict)  # run id -> services.case.RunRecord
    space: dict[str, Any] | None = None  # uqkit ParameterSpace.to_dict()
    designs: dict[str, Any] = field(default_factory=dict)  # name -> design record
    datasets: dict[str, str] = field(default_factory=dict)  # name -> Dataset path / Study dir
    surrogates: dict[str, Any] = field(default_factory=dict)  # name -> fitted surrogate record
    calibrations: dict[str, Any] = field(default_factory=dict)  # name -> calibration record

    def subscribe(self, callback: Callable[[str], None]) -> None:
        raise NotImplementedError

    def notify(self, topic: str) -> None:
        raise NotImplementedError

    def save(self, root: str | Path | None = None) -> Path:
        raise NotImplementedError

    @classmethod
    def load(cls, root: str | Path) -> Project:
        raise NotImplementedError

    def export_script(self, kind: str, name: str) -> str:
        """Plain Python script reproducing a campaign / surrogate / calibration headlessly."""
        raise NotImplementedError
