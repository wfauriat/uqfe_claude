"""Campaign and Surrogates tab tests (offscreen Qt). The 2-run campaign goes through the shared
session ``RunnerPool`` (conftest)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytestmark = pytest.mark.gui

from uqfe_workbench.services.project import Project  # noqa: E402
from uqfe_workbench.ui.jobs import RunnerBridge  # noqa: E402
from uqfe_workbench.ui.tabs.campaign import CampaignTab  # noqa: E402
from uqfe_workbench.ui.tabs.surrogates import SurrogatesTab  # noqa: E402


@pytest.fixture
def bridge(qtbot, borrowed_pool):
    b = RunnerBridge(borrowed_pool, interval_ms=50)
    b.is_real = True
    yield b
    b.stop()


def test_tabs_build_and_generate_design(qtbot, bridge):
    project = Project()
    camp = CampaignTab(project, bridge)
    sur = SurrogatesTab(project, bridge)
    qtbot.addWidget(camp)
    qtbot.addWidget(sur)
    camp.show()
    assert camp.space_table.rowCount() == 6 and "OK" in camp.issues.toPlainText()
    assert project.space is not None and project.space["params"][0]["name"] == "Re"
    camp.kind_box.setCurrentText("lhs")
    camp.n_spin.setValue(6)
    camp.generate()
    assert camp.design is not None and camp.design.n_runs == 6
    assert len(camp.pair.figure.axes) == 9
    assert "runs" in camp.cost_label.text() and "cost.md" in camp.cost_label.text()
    camp.kind_box.setCurrentText("saltelli")
    camp.n_spin.setValue(4)
    camp.generate()
    assert camp.design.n_runs == 4 * 5
    camp.unit_check.setChecked(True)
    # editing the space re-validates: a Re range straddling the onset gives a warning
    camp.space_table.item(0, 2).setText("lo=30, hi=70")
    assert "straddles" in camp.issues.toPlainText()
    sur.show()
    assert sur.fit_btn.isEnabled()


def test_two_run_campaign_and_dataset_browser(qtbot, bridge, tmp_path):
    project = Project()
    camp = CampaignTab(project, bridge)
    qtbot.addWidget(camp)
    camp.show()
    camp.dir_edit.setText(str(tmp_path / "study"))
    camp.level_spin.setValue(0)
    camp.runner_spin.setValue(2)
    camp.kind_box.setCurrentText("lhs")
    camp.n_spin.setValue(2)
    camp.generate()
    assert camp.design.n_runs == 2
    if bridge.is_real:  # keep real solver runs cheap and valid: only Re varies
        camp.space_table.item(1, 2).setText("lo=0.19, hi=0.21")
        camp.space_table.item(2, 2).setText("lo=0.045, hi=0.055")
        camp.generate()
    camp.start()
    assert camp.progress.maximum() == 1000
    qtbot.waitUntil(lambda: camp.dataset is not None, timeout=120_000 if bridge.is_real else 10_000)
    assert len(camp.dataset) == 2
    assert camp.run_table.rowCount() == 2
    assert (tmp_path / "study" / "campaign.json").exists()
    assert project.datasets and camp.start_btn.isEnabled()
    # browser: filter + scatter + send row
    assert camp.x_box.count() >= 3
    camp.status_box.setCurrentText("OK")
    camp.data_table.selectRow(0)
    got = []
    camp.row_sent.connect(got.append)
    camp.send_row()
    assert got and "Re" in got[0] and project.case["params"] == got[0]
    assert len(camp.scatter.figure.axes) >= 1


def test_surrogate_fit_in_background(qtbot, bridge, tmp_path):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (20, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.01 * rng.normal(size=20)
    from uqkit.data import Dataset

    ds = Dataset(["a", "b", "c"], X, np.zeros(20, int), {"y": y})
    ds.save(tmp_path / "toy")
    project = Project(datasets={"toy": str(tmp_path / "toy.npz")})
    sur = SurrogatesTab(project, bridge)
    qtbot.addWidget(sur)
    sur.show()
    sur.load_dataset("toy")
    qtbot.waitUntil(lambda: sur.ds is not None, timeout=10_000)
    assert sur.out_list.count() == 1 and len(sur._sliders) == 3
    sur.restart_spin.setValue(1)
    sur.fit()
    qtbot.waitUntil(lambda: sur.rec is not None, timeout=60_000)
    assert sur.metrics.rowCount() == 1
    assert float(sur.metrics.item(0, 1).text()) > 0.7  # Q2
    assert sur.hypers.rowCount() >= 3
    assert len(sur.val_canvas.figure.axes) == 1  # parity drawn
    assert sur.pred_table.rowCount() == 1
    sur.sliders = sur._sliders["a"].setValue(900)
    assert float(sur.pred_table.item(0, 1).text()) == pytest.approx(np.sin(2.7) + 0.25, abs=0.4)
    # sensitivity on the surrogate, in the background
    sur.sob_n.setValue(64)
    sur.run_sobol()
    qtbot.waitUntil(lambda: "evaluations" in sur.sens_label.text(), timeout=60_000)
    assert len(sur.sens_canvas.figure.axes) == 1
    sur.save_to_project()
    rec = project.surrogates["surrogate1"]
    assert rec["kind"] == "scalar" and rec["inputs"] == ["a", "b", "c"] and rec["outputs"] == ["y"]
    assert rec["dataset"].endswith("toy.npz") and callable(rec["model"].predict)
    _calibrate_with_stored_surrogate(qtbot, project)


def _calibrate_with_stored_surrogate(qtbot, project):
    """A surrogate fitted in the Surrogates tab is selectable and usable in Calibration, and the
    exported calibration script (refit + engine) compiles and runs."""
    import runpy

    from uqfe_workbench.ui.tabs.calibration import CalibrationTab
    from uqkit.space import Parameter, ParameterSpace, Uniform

    project.space = ParameterSpace([Parameter(n, Uniform(0, 1)) for n in "abc"]).to_dict()
    cal = CalibrationTab(project, None)  # created after the save: subscribes to "surrogate"
    qtbot.addWidget(cal)
    cal.add_obs_row("y", 0.8, 0.05)
    box = cal.obs_table.cellWidget(0, 3)
    assert [box.itemText(i) for i in range(box.count())] == ["surrogate1"]
    for i in range(cal.par_table.rowCount()):  # calibrate a and b, fix c
        cal._chk(i).setChecked(cal.par_table.item(i, 0).text() in ("a", "b"))
    cal.settings_edit.setPlainText("{'n_starts': 2, 'seed': 0}")
    cal.run()
    qtbot.waitUntil(lambda: not cal._busy, timeout=60_000)
    assert cal.result is not None and cal.result.engine == "laplace", cal.status.text()
    cal.name_edit.setText("c1")
    cal.save_to_project()
    src = project.export_script("calibration", "c1")
    compile(src, "calibration_script", "exec")
    sur_src = project.export_script("surrogate", "surrogate1")
    compile(sur_src, "surrogate_script", "exec")
    for text in (sur_src, src):
        f = Path(project.datasets["toy"]).parent / "script.py"
        f.write_text(text)
        runpy.run_path(str(f), run_name="__main__")


def test_field_surrogate_tab(qtbot, bridge):
    from uqfe_workbench.services import surrogates as S
    from uqkit.data import Dataset

    nodes, _ = S.field_triangulation(0, "speed")
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (10, 2))
    g1, g2 = np.sin(np.pi * nodes[:, 0] / 2.2), np.cos(4 * nodes[:, 1])
    F = (1 + X[:, [0]]) * g1 + X[:, [1]] ** 2 * g2
    ds = Dataset(["p", "q"], X, np.zeros(10, int), {"c": X[:, 0] + X[:, 1]}, {"speed": F})
    sur = SurrogatesTab(Project(), bridge)
    qtbot.addWidget(sur)
    sur.show()
    sur.set_dataset(ds)
    sur.out_list.clearSelection()
    sur.field_box.setCurrentText("speed")
    sur.level_spin.setValue(0)
    sur.restart_spin.setValue(1)
    sur.k_spin.setValue(3)
    sur.fit()
    qtbot.waitUntil(lambda: sur.frec is not None, timeout=90_000)
    assert sur.metrics.rowCount() == 1 and "field" in sur.metrics.item(0, 0).text()
    for view in ("POD energy", "mode maps", "field error map"):
        sur.val_view.setCurrentText(view)
        assert sur.val_canvas.figure.axes
    sur.std_check.setChecked(True)
    assert len(sur.pred_canvas.figure.axes) >= 4  # mean + std maps with colour bars
    sur.run_sobol_map()
    qtbot.waitUntil(lambda: "total Sobol" in sur.sens_label.text(), timeout=60_000)
