"""Calibration tab (offscreen): builds, runs Laplace + short Metropolis on the linear toy."""

import os

import pytest

pytestmark = pytest.mark.gui
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from uqfe_workbench.services.project import Project  # noqa: E402
from uqfe_workbench.ui.tabs.calibration import CalibrationTab  # noqa: E402
from uqkit.space import Normal, Parameter, ParameterSpace  # noqa: E402

D, K, SIG = 2, 3, 0.3
G = np.random.default_rng(3).normal(size=(K, D))
NAMES = ["a", "b"]


class Lin:
    def __init__(self, g):
        self.g = g

    def predict(self, X, return_std=False):
        mu = X @ self.g
        return (mu, np.zeros_like(mu)) if return_std else mu


@pytest.fixture
def tab(qtbot):
    pr = Project()
    pr.space = ParameterSpace([Parameter(n, Normal(0, 2.0)) for n in NAMES]).to_dict()
    for i in range(K):
        pr.surrogates[f"s{i}"] = {"model": Lin(G[i])}
    t = CalibrationTab(pr, None)
    qtbot.addWidget(t)
    th = np.array([0.7, -0.4])
    y = G @ th + SIG * np.random.default_rng(0).standard_normal(K)
    for i in range(K):
        t.add_obs_row(f"y{i}", float(y[i]), SIG)
        t.obs_table.cellWidget(i, 3).setCurrentText(f"s{i}")
    t.theta_edit.setText("a=0.7, b=-0.4")
    return t


def _wait(qtbot, t):
    qtbot.waitUntil(lambda: not t._busy, timeout=60000)


def test_tab_builds(tab):
    assert tab.par_table.rowCount() == D and tab.obs_table.rowCount() == K
    assert tab.engine_box.count() == 4 and tab.views.count() == 6


def test_laplace_then_metropolis_and_views(tab, qtbot):
    tab.run()  # laplace is the first engine
    assert tab._busy
    _wait(qtbot, tab)
    assert tab.result is not None and tab.result.engine == "laplace"
    tab.engine_box.setCurrentText("metropolis")
    tab.settings_edit.setPlainText("{'n_chains': 3, 'n_draws': 300, 'n_burn': 200, 'seed': 1}")
    tab.run()
    _wait(qtbot, tab)
    assert tab.result.engine == "metropolis" and tab.result.samples.shape == (3, 300, D)
    assert tab.diag_table.rowCount() == D and tab.diag_table.item(0, 7).text()
    assert tab.progress.value() == 100
    tab.name_edit.setText("c1")
    tab.save_to_project()
    assert "c1" in tab.project.calibrations


def test_cancel_and_synthetic(tab, qtbot):
    tab.engine_box.setCurrentText("metropolis")
    tab.settings_edit.setPlainText("{'n_chains': 2, 'n_draws': 200000, 'n_burn': 1000, 'seed': 1}")
    tab.run()
    tab.cancel()
    _wait(qtbot, tab)
    assert tab.result is None and "cancel" in tab.status.text()
    tab.seed_spin.setValue(4)
    tab.generate_synthetic()
    qtbot.waitUntil(lambda: tab.obs is not None, timeout=20000)
    assert tab.obs.source == "synthetic" and tab.obs.seed == 4 and tab.obs.warnings


def test_coverage_in_tab(tab, qtbot):
    tab.cov_n.setValue(8)
    tab.settings_edit.setPlainText("{'n_starts': 2, 'n_samples': 200, 'seed': 0}")
    tab.run_coverage()
    _wait(qtbot, tab)
    assert tab.coverage is not None and tab.coverage.empirical.shape == (3, D)
