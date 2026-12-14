"""Qt application: main window, menus, status bar, ops-log dock, Preferences (plan sections 3, 5).

Tab registry: ``MainWindow.add_tab(widget, title)`` adds any tab at run time. Optional tabs are
declared in :data:`TAB_REGISTRY` as ``(title, module, class_name)`` and are instantiated as
``cls(project, bridge, parent)`` when the module exists (or, if the module defines
``create_tab(window)``, through that function). Missing modules are skipped silently.
"""

from __future__ import annotations

import importlib
import os
import platform
import sys
import traceback
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import Any

from PySide6.QtCore import QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QSpinBox,
    QTabWidget,
    QWidget,
)

from uqfe_workbench.services.project import Project
from uqfe_workbench.ui import theme
from uqfe_workbench.ui.jobs import RunnerBridge, default_services, set_thread_cap
from uqfe_workbench.ui.widgets.ops_log import OpsLog

TAB_REGISTRY: list[tuple[str, str, str]] = [
    ("Campaign", "uqfe_workbench.ui.tabs.campaign", "CampaignTab"),
    ("Surrogates", "uqfe_workbench.ui.tabs.surrogates", "SurrogatesTab"),
    ("Calibration", "uqfe_workbench.ui.tabs.calibration", "CalibrationTab"),
]

CITATIONS = (
    "Schaefer, M. and Turek, S. (1996). Benchmark computations of laminar flow around a cylinder. "
    "In Flow Simulation with High-Performance Computers II, Notes on Numerical Fluid Mechanics 48.",
    "Hood, P. and Taylor, C. (1974). Navier-Stokes equations using mixed interpolation.",
    "Rasmussen, C. E. and Williams, C. K. I. (2006). Gaussian Processes for Machine Learning.",
    "Sobol', I. M. (2001). Global sensitivity indices for nonlinear mathematical models. "
    "Mathematics and Computers in Simulation 55.",
)


def physical_cores() -> int:
    """Physical core count from /proc/cpuinfo (falls back to logical // 2)."""
    logical = os.cpu_count() or 1
    try:
        seen: set[tuple[str, str]] = set()
        phys = core = ""
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("physical id"):
                phys = line.split(":")[1].strip()
            elif line.startswith("core id"):
                core = line.split(":")[1].strip()
                seen.add((phys, core))
        if seen:
            return len(seen)
    except OSError:
        pass
    return max(1, logical // 2)


class PreferencesDialog(QDialog):
    def __init__(self, settings: Any, theme_name: str = "system", parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        logical, phys = os.cpu_count() or 1, physical_cores()
        self.runners = QSpinBox()
        self.runners.setRange(1, logical)
        self.runners.setValue(int(settings.n_runners))
        self.runners.setToolTip("Worker processes for solver runs and campaigns")
        self.warn = QLabel("")
        self.warn.setStyleSheet("color: #c62828;")
        self.threads = QSpinBox()
        self.threads.setRange(1, logical)
        self.threads.setValue(int(settings.n_threads))
        self.threads.setToolTip("In-process thread-pool cap (fits, samplers, previews)")
        self.level = QSpinBox()
        self.level.setRange(0, 4)
        self.level.setValue(int(settings.default_level))
        self.theme_box = QComboBox()
        self.theme_box.addItems(list(theme.THEMES))
        self.theme_box.setCurrentText(theme_name)
        form = QFormLayout(self)
        form.addRow(f"Runner cap (physical cores: {phys}, logical: {logical})", self.runners)
        form.addRow("", self.warn)
        form.addRow("Thread-pool cap", self.threads)
        form.addRow("Default mesh level", self.level)
        form.addRow("Theme", self.theme_box)
        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        form.addRow(bb)
        self._phys = phys
        self.runners.valueChanged.connect(self._check)
        self._check(self.runners.value())

    def _check(self, n: int) -> None:
        self.warn.setText(
            f"Warning: {n} runners exceeds the {self._phys} physical cores (oversubscription)."
            if n > self._phys
            else ""
        )

    def values(self) -> dict[str, Any]:
        return {
            "n_runners": self.runners.value(),
            "n_threads": self.threads.value(),
            "default_level": self.level.value(),
            "theme": self.theme_box.currentText(),
        }


class MainWindow(QMainWindow):
    def __init__(
        self,
        project: Project | None = None,
        pool: Any = None,
        services: Any = None,
        load_registry: bool = True,
    ) -> None:
        super().__init__()
        self.setWindowTitle("UQFE Workbench")
        self.resize(1300, 850)
        self.project = project or Project()
        self.services = services or default_services()
        self.theme_name = "system"

        def _factory() -> Any:
            from uqfe_workbench.services.runners import RunnerPool

            return RunnerPool(self.project.settings.n_runners)

        self.bridge = RunnerBridge(pool if pool is not None else _factory, parent=self)
        set_thread_cap(self.project.settings.n_threads)

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        from uqfe_workbench.ui.tabs.case import CaseTab
        from uqfe_workbench.ui.tabs.results import ResultsTab

        self.case_tab = CaseTab(self.project, self.bridge, services=self.services)
        self.results_tab = ResultsTab(self.project, self.bridge, services=self.services)
        self.add_tab(self.case_tab, "Case")
        self.add_tab(self.results_tab, "Results")
        self.case_tab.run_finished.connect(self.show_results)
        if load_registry:
            self.load_registered_tabs()

        self.ops_log = OpsLog()
        self.dock = QDockWidget("Operations log (read-only)", self)
        self.dock.setWidget(self.ops_log)
        self.addDockWidget(self.dock_area(), self.dock)
        self.bridge.jobs_changed.connect(self.ops_log.update_jobs)
        self.bridge.jobs_changed.connect(self._refresh_status)
        self.bridge.log_record.connect(self.ops_log.append_log)
        self.bridge.job_error.connect(
            lambda jid, tb: self.ops_log.append_log(
                {"level": "ERROR", "name": "job", "msg": f"{jid}: {tb}", "pid": 0}
            )
        )

        self.jobs_label, self.runners_label, self.path_label = QLabel(), QLabel(), QLabel()
        for w in (self.jobs_label, self.runners_label, self.path_label):
            self.statusBar().addPermanentWidget(w)
        self._refresh_status([])
        self._build_menus()
        self._log_cursor = 0
        self._logbus_timer = QTimer(self)
        self._logbus_timer.setInterval(500)
        self._logbus_timer.timeout.connect(self._drain_logbus)
        if getattr(self.services, "logbus", None) is not None:
            self._logbus_timer.start()

    @staticmethod
    def dock_area() -> Any:
        from PySide6.QtCore import Qt

        return Qt.DockWidgetArea.BottomDockWidgetArea

    # -- tabs ----------------------------------------------------------------------------------
    def add_tab(self, widget: QWidget, title: str) -> int:
        return self.tabs.addTab(widget, title)

    def tab_titles(self) -> list[str]:
        return [self.tabs.tabText(i) for i in range(self.tabs.count())]

    def load_registered_tabs(self) -> None:
        for title, module, cls_name in TAB_REGISTRY:
            try:
                mod = importlib.import_module(module)
            except ModuleNotFoundError as exc:
                if exc.name and module.startswith(exc.name):
                    continue  # tab not installed yet
                self._tab_error(title, traceback.format_exc())
                continue
            except Exception:  # noqa: BLE001
                self._tab_error(title, traceback.format_exc())
                continue
            try:
                factory = getattr(mod, "create_tab", None)
                widget = (
                    factory(self) if factory else getattr(mod, cls_name)(self.project, self.bridge)
                )
                self.add_tab(widget, title)
            except Exception:  # noqa: BLE001 - a broken optional tab must not block the shell
                self._tab_error(title, traceback.format_exc())

    def _tab_error(self, title: str, tb: str) -> None:
        w = QLabel(f"Tab '{title}' failed to load:\n\n{tb}")
        w.setWordWrap(True)
        self.add_tab(w, f"{title} (error)")

    def show_results(self, run_id: str) -> None:
        self.results_tab.show_run(run_id)
        self.tabs.setCurrentWidget(self.results_tab)

    # -- status --------------------------------------------------------------------------------
    def _refresh_status(self, jobs: Any) -> None:
        running = [j for j in jobs if j.status in ("running", "queued")]
        used = sum(len(j.workers) for j in running)
        self.jobs_label.setText(f"Jobs running: {len(running)}")
        self.runners_label.setText(f"Runners: {used}/{self.project.settings.n_runners}")
        self.path_label.setText(f"Project: {self.project.root or '(unsaved)'}")

    # -- menus ---------------------------------------------------------------------------------
    def _act(self, menu: Any, text: str, slot: Any, shortcut: str | None = None) -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(shortcut)
        a.triggered.connect(lambda _c=False: slot())
        menu.addAction(a)
        return a

    def _build_menus(self) -> None:
        m = self.menuBar().addMenu("&File")
        self._act(m, "&New project", self.new_project, "Ctrl+N")
        self._act(m, "&Open project...", self.open_project, "Ctrl+O")
        self._act(m, "&Save project", self.save_project, "Ctrl+S")
        self._act(m, "Save project &as...", lambda: self.save_project(ask=True))
        m.addSeparator()
        self._act(m, "&Export script...", self.export_script)
        m.addSeparator()
        self._act(m, "&Preferences...", self.open_preferences)
        self._act(m, "&Quit", self.close, "Ctrl+Q")
        v = self.menuBar().addMenu("&View")
        v.addAction(self.dock.toggleViewAction())
        h = self.menuBar().addMenu("&Help")
        self._act(h, "&About", self.about)

    def _notify_all(self) -> None:
        for topic in (
            "case",
            "run",
            "space",
            "design",
            "dataset",
            "surrogate",
            "calibration",
            "settings",
        ):
            try:
                self.project.notify(topic)
            except NotImplementedError:
                pass

    def _replace_project(self, new: Project) -> None:
        """Replace the content of the shared Project in place (tabs keep their reference)."""
        for f in dc_fields(new):
            if f.name != "settings":
                setattr(self.project, f.name, getattr(new, f.name))
        for f in dc_fields(new.settings):
            setattr(self.project.settings, f.name, getattr(new.settings, f.name))
        self._notify_all()
        self._refresh_status([])

    def new_project(self) -> None:
        self._replace_project(Project())

    def open_project(self, path: str | None = None) -> None:
        if path is None:
            path = QFileDialog.getExistingDirectory(self, "Open project directory")
        if path:
            try:
                self._replace_project(Project.load(path))
            except Exception:  # noqa: BLE001
                QMessageBox.critical(self, "Open project", traceback.format_exc())

    def save_project(self, ask: bool = False, path: str | None = None) -> None:
        if path is None and (ask or self.project.root is None):
            path = QFileDialog.getExistingDirectory(self, "Save project in directory")
            if not path:
                return
        try:
            self.project.save(path)
            self._refresh_status([])
            self.statusBar().showMessage("Project saved", 3000)
        except Exception:  # noqa: BLE001
            QMessageBox.critical(self, "Save project", traceback.format_exc())

    def export_script(self) -> None:
        items = [
            f"{k}:{n}"
            for k, d in (
                ("campaign", self.project.designs),
                ("surrogate", self.project.surrogates),
                ("calibration", self.project.calibrations),
            )
            for n in d
        ]
        if not items:
            QMessageBox.information(self, "Export script", "Nothing to export yet.")
            return
        item, ok = QInputDialog.getItem(self, "Export script", "Item", items, 0, False)
        if not ok:
            return
        kind, name = item.split(":", 1)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save script", f"{kind}_{name}.py", "Python (*.py)"
        )
        if path:
            try:
                Path(path).write_text(self.project.export_script(kind, name))
            except Exception:  # noqa: BLE001
                QMessageBox.critical(self, "Export script", traceback.format_exc())

    # -- preferences ---------------------------------------------------------------------------
    def open_preferences(self) -> None:
        dlg = PreferencesDialog(self.project.settings, self.theme_name, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.apply_preferences(dlg.values())

    def apply_preferences(self, v: dict[str, Any]) -> None:
        s = self.project.settings
        s.n_threads = int(v.get("n_threads", s.n_threads))
        s.default_level = int(v.get("default_level", s.default_level))
        set_thread_cap(s.n_threads)
        n = int(v.get("n_runners", s.n_runners))
        s.n_runners = n
        if self.bridge.has_pool:  # otherwise the lazily created pool picks the setting up
            self.bridge.pool.set_n_runners(n)
        if "theme" in v:
            self.theme_name = v["theme"]
            app = QApplication.instance()
            if app is not None:
                theme.apply_theme(app, self.theme_name)
        try:
            self.project.notify("settings")
        except NotImplementedError:
            pass
        self._refresh_status([])

    def about(self) -> None:
        QMessageBox.about(self, "About UQFE Workbench", self.about_text())

    @staticmethod
    def about_text() -> str:
        import importlib.metadata as md

        import matplotlib
        import numpy
        import PySide6

        try:
            ver = md.version("uqfe")
        except md.PackageNotFoundError:
            ver = "dev"
        lines = [
            f"UQFE Workbench (uqfe {ver})",
            f"Python {platform.python_version()}, numpy {numpy.__version__}, "
            f"matplotlib {matplotlib.__version__}, PySide6 {PySide6.__version__}",
            "",
            "References:",
            *[f"- {c}" for c in CITATIONS],
        ]
        return "\n".join(lines)

    # -- logbus --------------------------------------------------------------------------------
    def _drain_logbus(self) -> None:
        """Forward services.logbus records (main-process log) to the ops log."""
        bus = getattr(self.services, "logbus", None)
        get = getattr(bus, "get_logbus", None)
        if get is None:
            return
        try:
            recs = get().records(since=self._log_cursor)
        except Exception:  # noqa: BLE001
            return
        for r in recs:
            self._log_cursor = max(self._log_cursor, int(r.get("seq", 0)))
            self.ops_log.append_log(r)

    def closeEvent(self, event: Any) -> None:  # noqa: N802
        self.bridge.stop()
        if self.bridge.has_pool:
            try:
                self.bridge.pool.shutdown(wait=False)
            except Exception:  # noqa: BLE001
                pass
        super().closeEvent(event)


def run_app(argv: list[str] | None = None) -> int:
    """Start the workbench. ``--autoclose MS`` (or env UQFE_WB_AUTOCLOSE_MS) closes the window
    after MS milliseconds (smoke test under QT_QPA_PLATFORM=offscreen)."""
    argv = list(sys.argv if argv is None else argv)
    auto = os.environ.get("UQFE_WB_AUTOCLOSE_MS")
    if "--autoclose" in argv:
        i = argv.index("--autoclose")
        auto = argv[i + 1]
        del argv[i : i + 2]
    app = QApplication.instance() or QApplication(argv)
    win = MainWindow()
    win.show()
    if auto:
        QTimer.singleShot(int(auto), win.close)
    return app.exec()


__all__ = ["MainWindow", "PreferencesDialog", "TAB_REGISTRY", "run_app"]
