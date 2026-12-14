"""Log bus: bounded ring buffer of log records for the read-only operations log (pure Python).

``LogBus`` is a ``logging.Handler`` collecting records of the ``uqfe_workbench`` logger tree (and
any other logger it is attached to); worker processes forward their records as plain dicts
(``add_record``). The UI reads them with ``records(since=...)`` (monotonic sequence numbers, so an
incremental poll only sees new rows) and a level filter; ``save(path)`` writes a text log.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

DEFAULT_CAPACITY = 5000


def _level_no(level: int | str | None) -> int:
    if level is None:
        return 0
    if isinstance(level, int):
        return level
    n = logging.getLevelName(str(level).upper())
    return n if isinstance(n, int) else 0


class LogBus(logging.Handler):
    """Thread-safe ring buffer of records ``{"seq", "time", "level", "levelno", "name", "msg",
    "pid", "source"}`` (``source`` is ``"main"`` or ``"worker"``)."""

    def __init__(self, capacity: int = DEFAULT_CAPACITY, level: int = logging.DEBUG) -> None:
        super().__init__(level)
        self._buf: deque[dict[str, Any]] = deque(maxlen=capacity)
        self._lock_buf = threading.Lock()
        self._seq = 0

    # -- producers ------------------------------------------------------------------------
    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if record.exc_info and record.exc_text is None:
                msg += "\n" + logging.Formatter().formatException(record.exc_info)
            elif record.exc_text:
                msg += "\n" + record.exc_text
        except Exception:  # noqa: BLE001 - logging must never raise
            msg = str(record.msg)
        self.add_record(
            {
                "time": record.created,
                "level": record.levelname,
                "levelno": record.levelno,
                "name": record.name,
                "msg": msg,
                "pid": os.getpid(),
                "source": "main",
            }  # fmt: skip
        )

    def add_record(self, rec: dict[str, Any]) -> dict[str, Any]:
        """Append a (possibly worker-forwarded) record dict; missing fields are filled in."""
        r = dict(rec)
        r.setdefault("time", time.time())
        r.setdefault("level", "INFO")
        r["levelno"] = int(r.get("levelno", _level_no(r["level"])))
        r.setdefault("name", "")
        r.setdefault("msg", "")
        r.setdefault("pid", os.getpid())
        r.setdefault("source", "worker" if r["pid"] != os.getpid() else "main")
        with self._lock_buf:
            self._seq += 1
            r["seq"] = self._seq
            self._buf.append(r)
        return r

    # -- consumers ------------------------------------------------------------------------
    def records(
        self,
        since: int = 0,
        min_level: int | str | None = None,
        contains: str | None = None,
    ) -> list[dict[str, Any]]:
        """Records with ``seq > since`` at or above ``min_level`` (name or number), oldest first."""
        lo = _level_no(min_level)
        with self._lock_buf:
            out = [r for r in self._buf if r["seq"] > since and r["levelno"] >= lo]
        if contains:
            q = contains.lower()
            out = [r for r in out if q in r["msg"].lower() or q in r["name"].lower()]
        return out

    @property
    def last_seq(self) -> int:
        return self._seq

    def clear(self) -> None:
        with self._lock_buf:
            self._buf.clear()

    @staticmethod
    def format(rec: dict[str, Any]) -> str:
        ts = time.strftime("%H:%M:%S", time.localtime(rec["time"]))
        ms = int((rec["time"] % 1) * 1000)
        return f"{ts}.{ms:03d} {rec['level']:<8} [{rec['pid']}] {rec['name']}: {rec['msg']}"

    def save(self, path: str | Path, min_level: int | str | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(self.format(r) for r in self.records(min_level=min_level)) + "\n")
        return path


_BUS: LogBus | None = None


def get_logbus() -> LogBus:
    """Process-wide bus, attached to the ``uqfe_workbench`` logger on first use."""
    global _BUS
    if _BUS is None:
        _BUS = LogBus()
        root = logging.getLogger("uqfe_workbench")
        root.addHandler(_BUS)
        if root.level == logging.NOTSET or root.level > logging.INFO:
            root.setLevel(logging.INFO)
    return _BUS


class QueueLogHandler(logging.Handler):
    """Worker-side handler: forwards records as plain dicts through ``send(dict)``."""

    def __init__(self, send: Any, level: int = logging.INFO) -> None:
        super().__init__(level)
        self._send = send

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = record.getMessage()
            if record.exc_info:
                msg += "\n" + logging.Formatter().formatException(record.exc_info)
            self._send(
                {
                    "time": record.created,
                    "level": record.levelname,
                    "levelno": record.levelno,
                    "name": record.name,
                    "msg": msg,
                    "pid": os.getpid(),
                    "source": "worker",
                }  # fmt: skip
            )
        except Exception:  # noqa: BLE001
            pass
