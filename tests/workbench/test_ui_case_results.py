"""Case and Results tab tests (offscreen Qt): fake services, then the real RunnerPool."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytestmark = pytest.mark.gui

from PySide6.QtCore import Qt  # noqa: E402
from wb_ui_fakes import FakePool, make_services  # noqa: E402

from uqfe_workbench.services.project import Project  # noqa: E402
from uqfe_workbench.ui.app import MainWindow  # noqa: E402
from uqfe_workbench.ui.widgets.param_form import ParamForm  # noqa: E402
from uqfe_workbench.ui.widgets.run_table import RunTable  # noqa: E402


def _window(qtbot, pool):
    w = MainWindow(Project(), pool=pool, services=make_services(), load_registry=False)
    qtbot.addWidget(w)
    w.show()
    return w


def test_param_form_values_units_validation(qtbot):
    from wb_ui_fakes import TABLE

    f = ParamForm(TABLE)
    qtbot.addWidget(f)
    assert f.values()["U_max"] == pytest.approx(0.3)
    assert f._spins["U_max"].suffix() == " m/s"
    assert f._spins["U_max"].toolTip() == "peak inflow"
    seen = []
    f.changed.connect(lambda: seen.append(1))
    f.set_values({"U_max": 1.0})
    assert f._spins["U_max"].value() == pytest.approx(1.0) and seen
    f._sliders["U_max"].setValue(0)
    assert f._spins["U_max"].value() == pytest.approx(0.05)
    f.set_derived({"Re": 12.3})
    assert "Re = 12.3" in f.derived_label.text()
    f.set_regime("near onset")
    assert "near onset" in f.regime_badge.text()
    f.set_messages(["radius: too large"])
    assert f._rows["radius"][1].text() == "radius: too large"
    assert f._rows["nu"][1].isHidden()


def test_run_table_read_only_and_coloured(qtbot):
    t = RunTable()
    qtbot.addWidget(t)
    t.set_runs(
        [
            {"id": "a", "status": "ok", "hash": "h", "wall_time": 1.5},
            {"id": "b", "status": "failed", "hash": "g", "wall_time": 0.2},
        ]
    )
    assert t.rowCount() == 2
    assert not (t.item(0, 0).flags() & Qt.ItemFlag.ItemIsEditable)
    assert t.item(0, 1).background().color() != t.item(1, 1).background().color()


def test_case_tab_validity_and_fake_run_to_results(qtbot):
    pool = FakePool(duration=0.5)
    w = _window(qtbot, pool)
    case = w.case_tab
    assert case.run_btn.isEnabled()
    case.form.set_values({"radius": 0.19})
    assert not case.run_btn.isEnabled()  # invalid geometry disables Run
    case.form.set_values({"radius": 0.05})
    assert case.run_btn.isEnabled()
    case.preset_box.setCurrentIndex(1)
    case._apply_preset(1)
    assert case.mode == "steady"
    qtbot.wait(300)  # debounced preview thread
    case.mesh_check.setChecked(True)

    ticks = []
    from PySide6.QtCore import QTimer

    tm = QTimer()
    tm.timeout.connect(lambda: ticks.append(1))
    tm.start(10)
    qtbot.mouseClick(case.run_btn, Qt.MouseButton.LeftButton)
    assert case._job is not None and not case.run_btn.isEnabled() and case.cancel_btn.isEnabled()
    n0 = len(ticks)
    qtbot.waitUntil(lambda: w.tabs.currentWidget() is w.results_tab, timeout=8000)
    assert len(ticks) - n0 > 10  # responsive during the job
    tm.stop()
    assert case._job is None and list(w.project.runs) == ["J1"]
    res = w.results_tab
    assert res.run_id == "J1"
    assert res.field_box.count() == 2
    assert res.qoi_table.rowCount() == 2
    assert res.qoi_table.item(0, 3).text() == "pass" and res.qoi_table.item(1, 3).text() == "FAIL"
    assert (
        res.qoi_table.item(0, 3).background().color()
        != res.qoi_table.item(1, 3).background().color()
    )
    assert res.field_canvas.figure.axes  # contour was drawn


def test_case_tab_cancel(qtbot):
    pool = FakePool(duration=3.0)
    w = _window(qtbot, pool)
    w.case_tab.mode_box.setCurrentText("unsteady")
    w.case_tab.start_run()
    qtbot.waitUntil(lambda: w.case_tab.progress.value() > 0, timeout=3000)
    w.case_tab.cancel_run()
    qtbot.waitUntil(lambda: w.case_tab._job is None, timeout=3000)
    assert w.case_tab.run_btn.isEnabled() and not w.case_tab.cancel_btn.isEnabled()
    assert "cancelled" in w.case_tab.status_label.text()
    assert w.project.runs == {}


def test_case_tab_failed_run_logged(qtbot):
    pool = FakePool(duration=0.2, fail=True)
    w = _window(qtbot, pool)
    w.case_tab.start_run()
    qtbot.waitUntil(lambda: w.case_tab._job is None, timeout=4000)
    assert "boom" in w.case_tab.status_label.text()
    assert "boom" in w.ops_log.text()


def test_unsteady_case_live_cl_plot_and_results_forces(qtbot):
    pool = FakePool(duration=0.5)
    w = _window(qtbot, pool)
    w.case_tab.mode_box.setCurrentText("unsteady")
    assert not w.case_tab.cl_plot.isHidden()
    w.case_tab.start_run()
    qtbot.waitUntil(lambda: w.case_tab._job is None, timeout=6000)
    assert w.case_tab._cl_t
    assert w.results_tab.forces_canvas.figure.axes  # histories + spectrum drawn


def test_results_profile_and_exports(qtbot, tmp_path):
    pool = FakePool(duration=0.2)
    w = _window(qtbot, pool)
    w.case_tab.mode_box.setCurrentText("unsteady")
    w.case_tab.start_run()
    qtbot.waitUntil(lambda: w.case_tab._job is None and bool(w.project.runs), timeout=6000)
    res = w.results_tab
    res.stream_check.setChecked(True)
    res.iso_check.setChecked(True)
    res.zoom_box.setCurrentIndex(1)
    res.plot_profile()
    assert res.profile_canvas.figure.axes
    res.sub_tabs.setCurrentIndex(0)
    res.export_figure(str(tmp_path / "f.png"))
    res.export_figure(str(tmp_path / "f.svg"))
    res.export_csv(str(tmp_path / "q.csv"))
    res.export_npz(str(tmp_path / "f.npz"))
    for n in ("f.png", "f.svg", "q.csv", "f.npz"):
        assert (tmp_path / n).stat().st_size > 0
    assert "C_D" in (tmp_path / "q.csv").read_text()


def _runners_ready() -> bool:
    import inspect

    from uqfe_workbench.services import runners

    return "NotImplementedError" not in inspect.getsource(runners.RunnerPool.__init__)


class _InlinePool(FakePool):
    """Real services.case.run_case in a thread, fake process pool (used until RunnerPool lands)."""

    def _work(self, jid, params, level, mode):
        from uqfe_workbench.services import case as case_svc
        from uqfe_workbench.services.runners import Event

        try:
            self._records[jid] = case_svc.run_case(params, level, mode, None)
            self._jobs[jid].status = "done"
            self._push(Event(jid, "result", jid))
        except Exception:  # noqa: BLE001
            import traceback

            self._jobs[jid].status = "failed"
            self._push(Event(jid, "error", traceback.format_exc()))


def _real_run_checks(qtbot, w, tmp_path):
    case = w.case_tab
    case.preset_box.setCurrentIndex(1)
    case._apply_preset(1)  # DFG 2D-1, level 0, steady
    qtbot.waitUntil(lambda: case.run_btn.isEnabled(), timeout=3000)
    case.start_run()
    qtbot.waitUntil(lambda: w.tabs.currentWidget() is w.results_tab, timeout=60000)
    res = w.results_tab
    assert res.field_box.count() >= 3
    assert res.field_canvas.figure.axes, "contour plot missing"
    names = [res.qoi_table.item(i, 0).text() for i in range(res.qoi_table.rowCount())]
    assert "C_D" in names
    row = names.index("C_D")
    assert res.qoi_table.item(row, 3).text() == "pass"  # DFG 2D-1 reference interval
    res.field_box.setCurrentText("vorticity")
    res.redraw_field()
    res.stream_check.setChecked(True)
    res.plot_profile()
    res.export_npz(str(tmp_path / "f.npz"))
    assert (tmp_path / "f.npz").stat().st_size > 0
    assert w.project.runs


def test_real_services_inline_pool_steady_level0(qtbot, tmp_path):
    from uqfe_workbench.services import case as case_svc

    if not hasattr(case_svc, "run_case") or _runners_ready():
        pytest.skip("covered by the real RunnerPool test (or run_case missing)")
    w = MainWindow(Project(), pool=_InlinePool(), load_registry=False)
    qtbot.addWidget(w)
    w.show()
    _real_run_checks(qtbot, w, tmp_path)


def test_real_runner_pool_steady_level0_and_cancel(qtbot, tmp_path):
    if not _runners_ready():
        pytest.skip("services.runners.RunnerPool not implemented yet")
    from uqfe_workbench.services.runners import RunnerPool

    w = MainWindow(Project(), pool=RunnerPool(1), load_registry=False)
    qtbot.addWidget(w)
    w.show()
    # cancel first, then a full run
    w.case_tab.start_run()
    w.case_tab.cancel_run()
    qtbot.waitUntil(lambda: w.case_tab._job is None, timeout=10000)
    _real_run_checks(qtbot, w, tmp_path)
