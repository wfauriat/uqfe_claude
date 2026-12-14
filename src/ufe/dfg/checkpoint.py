"""Atomic checkpoint files for long (unsteady) runs, keyed by ``DFGConfig.hash()``.

A checkpoint is one ``.npz`` holding the complete run state (flow fields at steps ``n`` and
``n-1``, time, step counter, histories and statistics accumulators) plus the configuration hash.
Writes go to a temporary file in the same directory followed by ``os.replace`` (atomic on POSIX),
so a crash never leaves a half-written checkpoint. Floats round-trip exactly through ``npz``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

_HASH_KEY = "__config_hash__"


def checkpoint_path(directory: str | os.PathLike, config_hash: str) -> Path:
    return Path(directory) / f"ufe_run_{config_hash}.npz"


def save_checkpoint(directory: str | os.PathLike, config_hash: str, state: dict) -> Path:
    """Atomically write ``state`` (name -> array-like) for the run with this config hash."""
    path = checkpoint_path(directory, config_hash)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    payload = {k: np.asarray(v) for k, v in state.items()}
    payload[_HASH_KEY] = np.asarray(config_hash)
    with open(tmp, "wb") as fh:
        np.savez(fh, **payload)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def load_checkpoint(directory: str | os.PathLike, config_hash: str) -> dict | None:
    """Return the saved state, or None if absent, unreadable or belonging to another config."""
    path = checkpoint_path(directory, config_hash)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    except (OSError, ValueError, EOFError):
        return None
    if str(data.pop(_HASH_KEY, "")) != config_hash:
        return None
    return data


def remove_checkpoint(directory: str | os.PathLike, config_hash: str) -> None:
    checkpoint_path(directory, config_hash).unlink(missing_ok=True)
