"""Shell tests: main window, preferences, ops log, jobs bridge, responsiveness (offscreen Qt)."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytestmark = pytest.mark.gui

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QAbstractItemView, QLineEdit  # noqa: E402

from uqfe_workbench.services.project import Project  # noqa: E402
from uqfe_workbench.services.runners import Event, JobInfo, WorkerInfo  # noqa: E402
from uqfe_workbench.ui.app import MainWindow, PreferencesDialog, run_app  # noqa: E402
from uqfe_workbench.ui.jobs import RunnerBridge, run_in_thread  # noqa: E402
from uqfe_workbench.ui.widgets.ops_log import OpsLog  # noqa: E402


class FakePool:
    def __init__(self, n: int = 2) -> None:
        self.n = n
        self.set_calls: list[int] = []
        self._events: list[Event] = []
        self._jobs = [
            JobInfo(
                "J1",
                "campaign",
                "demo",
                "running",
                0.4,
                2,
                5,
                1,
                3.0,
                4.5,
                workers=[WorkerInfo(4242, 87.0, 310.0, "abc123")],
            )
        ]

    def set_n_runners(self, n: int) -> None:
        self.set_calls.append(n)
        self.n = n

    def poll(self):
        ev, self._events = self._events, []
        return ev

    def jobs(self):
        return list(self._jobs)

    def shutdown(self, wait: bool = False) -> None:
        pass


def _svc():
    return SimpleNamespace(case=None, results=None, fields=None, forces=None, logbus=None)


@pytest.fixture
def window(qtbot, monkeypatch):
    # Case / Results tabs need services.case: use the fakes of the case/results test module.
    from wb_ui_fakes import make_services

    pool = FakePool()
    w = MainWindow(Project(), pool=pool, services=make_services(), load_registry=False)
    qtbot.addWidget(w)
    w.show()
    w.fake_pool = pool
    return w


def test_window_builds_with_tabs(window):
    assert window.tab_titles()[:2] == ["Case", "Results"]
    window.add_tab(__import__("PySide6.QtWidgets", fromlist=["QLabel"]).QLabel("x"), "Extra")
    assert "Extra" in window.tab_titles()
    assert window.dock.widget() is window.ops_log


def test_preferences_set_runner_cap(window):
    dlg = PreferencesDialog(window.project.settings, "system")
    dlg.runners.setValue(1)
    dlg.threads.setValue(3)
    dlg.theme_box.setCurrentText("dark")
    window.apply_preferences(dlg.values())
    assert window.project.settings.n_runners == 1
    assert window.project.settings.n_threads == 3
    assert window.theme_name == "dark"
    window.apply_preferences({"theme": "system"})
    # bridge has a pool => set_n_runners is called
    assert window.fake_pool.set_calls == [1, 1]
    assert window.runners_label.text().endswith("/1")


def test_preferences_warning_above_physical_cores(qtbot):
    from uqfe_workbench.ui.app import physical_cores

    dlg = PreferencesDialog(Project().settings)
    qtbot.addWidget(dlg)
    dlg.runners.setValue(dlg.runners.maximum())
    if dlg.runners.maximum() > physical_cores():
        assert "Warning" in dlg.warn.text()
    dlg.runners.setValue(1)
    assert dlg.warn.text() == ""


def test_ops_log_read_only_and_shows_fake_job(window, qtbot):
    ops = window.ops_log
    qtbot.waitUntil(lambda: ops.table.rowCount() == 2, timeout=3000)  # job row + worker row
    assert ops.table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    assert ops.view.isReadOnly()
    for r in range(ops.table.rowCount()):
        for c in range(ops.table.columnCount()):
            it = ops.table.item(r, c)
            if it is not None:
                assert not (it.flags() & it.flags().ItemIsEditable)
    assert "J1" in ops.table.item(0, 0).text()
    assert ops.table.item(1, 5).text() == "4242"
    assert ops.table.item(1, 6).text() == "abc123"
    # no command input: the only line edit is the log search box
    edits = ops.findChildren(QLineEdit)
    assert edits == [ops.search]
    assert "Jobs running: 1" in window.jobs_label.text()


def test_ops_log_filter_search_save(qtbot, tmp_path):
    ops = OpsLog()
    qtbot.addWidget(ops)
    ops.append_log({"level": "DEBUG", "name": "a", "msg": "hidden detail"})
    ops.append_log({"level": "INFO", "name": "a", "msg": "hello world", "pid": 7})
    ops.append_log({"level": "ERROR", "name": "b", "msg": "boom"})
    assert "hidden" not in ops.text() and "hello" in ops.text()
    ops.level_box.setCurrentText("ERROR")
    assert "hello" not in ops.text() and "boom" in ops.text()
    ops.level_box.setCurrentText("DEBUG")
    ops.search.setText("hidden")
    assert ops.text().count("\n") == 0 and "hidden" in ops.text()
    ops.save(str(tmp_path / "x.log"))
    assert "boom" in (tmp_path / "x.log").read_text()


def test_bridge_emits_signals(qtbot):
    pool = FakePool()
    pool._events = [
        Event("J1", "progress", {"t": 1.0}),
        Event("J1", "log", {"level": "INFO", "name": "w", "msg": "m", "pid": 1}),
        Event("J1", "result", "rid"),
        Event("J1", "error", "tb"),
        Event("J1", "status", pool._jobs[0]),
    ]
    bridge = RunnerBridge(pool, interval_ms=20)
    got = []
    bridge.job_progress.connect(lambda j, p: got.append(("progress", p)))
    bridge.log_record.connect(lambda r: got.append(("log", r["msg"])))
    bridge.job_result.connect(lambda j, p: got.append(("result", p)))
    bridge.job_error.connect(lambda j, t: got.append(("error", t)))
    bridge.job_status.connect(lambda i: got.append(("status", i.job_id)))
    qtbot.waitUntil(lambda: len(got) == 5, timeout=2000)
    assert {g[0] for g in got} == {"progress", "log", "result", "error", "status"}
    bridge.stop()


def test_lazy_pool_factory(qtbot):
    made = []
    bridge = RunnerBridge(lambda: made.append(1) or FakePool())
    assert not bridge.has_pool and made == []
    assert isinstance(bridge.pool, FakePool) and made == [1]
    bridge.stop()


def test_run_in_thread_result_error_progress_and_responsive(qtbot):
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(10)
    out, err, prog = [], [], []

    def slow(x, progress=None):
        for i in range(5):
            time.sleep(0.1)
            progress(i)
        return x * 2

    run_in_thread(slow, 21, on_result=out.append, on_error=err.append, on_progress=prog.append)
    n0 = len(ticks)
    qtbot.waitUntil(lambda: out != [], timeout=5000)
    assert out == [42] and prog == [0, 1, 2, 3, 4]
    assert len(ticks) - n0 >= 10  # the event loop kept running during the 0.5 s job
    run_in_thread(lambda: 1 / 0, on_error=err.append)
    qtbot.waitUntil(lambda: err != [], timeout=3000)
    assert "ZeroDivisionError" in err[0]
    timer.stop()


def test_project_actions_replace_in_place(window):
    window.project.runs["r"] = object()
    window.new_project()
    assert window.project.runs == {}


def test_about_text_has_citations():
    t = MainWindow.about_text()
    assert "Turek" in t and "PySide6" in t


def test_run_app_autoclose(monkeypatch, qtbot):
    monkeypatch.setenv("UQFE_WB_AUTOCLOSE_MS", "300")
    from wb_ui_fakes import make_services

    import uqfe_workbench.ui.app as app_mod

    monkeypatch.setattr(
        app_mod,
        "MainWindow",
        lambda: MainWindow(
            Project(), pool=FakePool(), services=make_services(), load_registry=False
        ),
    )
    t0 = time.time()
    assert run_app(["prog"]) == 0
    assert time.time() - t0 < 5
