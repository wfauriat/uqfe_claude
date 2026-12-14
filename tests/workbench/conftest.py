"""Shared workbench fixtures: one RunnerPool and one real level-0 steady run per test session
(workers stay warm, so the mesh / import cost is paid once)."""

from __future__ import annotations

import pytest

BASE = {"U_max": 0.3, "nu": 1e-3}


class BorrowedPool:
    """Proxy of the session pool whose ``shutdown`` is a no-op (windows/bridges close it)."""

    def __init__(self, pool) -> None:
        self._pool = pool

    def shutdown(self, wait: bool = False) -> None:
        pass

    def __getattr__(self, name):
        return getattr(self._pool, name)


@pytest.fixture(scope="session")
def session_pool():
    from uqfe_workbench.services import runners

    p = runners.RunnerPool(2)
    yield p
    p.shutdown()


@pytest.fixture
def borrowed_pool(session_pool):
    session_pool.set_n_runners(2)
    return BorrowedPool(session_pool)


@pytest.fixture(scope="session")
def steady_record():
    from uqfe_workbench.services import case

    return case.run_case(BASE, 0, "steady", {})


@pytest.fixture(scope="session")
def snap_record():
    """Real level-0 unsteady run capped at 10 steps with 6 uniform snapshots."""
    from uqfe_workbench.services import case

    p = {"U_max": 1.5, "nu": 1e-3, "dt": 0.02, "t_end": 0.2}
    return case.run_case(p, 0, "unsteady", {"snapshots": {"mode": "uniform", "n": 6}})
