"""Campaign tab (plan section 4.3): space editor, design generator, run panel, dataset browser.

All numerics live in ``services.campaign``; this module only wires widgets. Campaign runs go
through ``RunnerBridge.pool.submit_campaign`` (a resumable ``uqkit.study.Study`` directory);
"Pause" cancels the job and "Resume" resubmits the same design (finished runs are cached).
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from uqfe_workbench.services import campaign as svc
from uqfe_workbench.services.plotting import doe as pdoe
from uqfe_workbench.ui.jobs import run_in_thread
from uqfe_workbench.ui.widgets.mpl_canvas import MplCanvas
from uqfe_workbench.ui.widgets.run_table import RunTable

SPACE_COLUMNS = ["name", "distribution", "parameters", "role", "unit"]
STATUSES = ["all", "OK", "DIVERGED", "NOT_CONVERGED", "INVALID_INPUT", "TIMEOUT", "ERROR"]


def notify(project: Any, topic: str) -> None:
    try:
        project.notify(topic)
    except NotImplementedError:
        pass


def fmt_params(p: dict[str, float]) -> str:
    return ", ".join(f"{k}={v:g}" for k, v in p.items())


def parse_params(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for part in text.replace(";", ",").split(","):
        if part.strip():
            k, v = part.split("=")
            out[k.strip()] = float(v)
    return out


class CampaignTab(QWidget):
    row_sent = Signal(dict)  # parameters of a dataset row sent to Case / Results
    dataset_changed = Signal(str)  # name in project.datasets

    def __init__(self, project: Any, bridge: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project, self.bridge = project, bridge
        self.design: svc.DesignRecord | None = None
        self.dataset: Any = None
        self.dataset_name = ""
        self._job: str | None = None
        self._pilot_job: str | None = None
        self._pilot_dir = ""
        self._paused = False
        self._last_cost: svc.CostEstimate | None = None
        self._run_args: dict[str, Any] = {}

        self.pages = QTabWidget()
        self.pages.addTab(self._build_space_page(), "Space")
        self.pages.addTab(self._build_design_page(), "Design")
        self.pages.addTab(self._build_run_page(), "Run")
        self.pages.addTab(self._build_data_page(), "Dataset")
        lay = QVBoxLayout(self)
        lay.addWidget(self.pages)

        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.refresh_runs)
        for sig, slot in (
            ("job_status", self._on_job_status),
            ("job_result", self._on_job_result),
            ("job_error", self._on_job_error),
        ):
            getattr(self.bridge, sig).connect(slot)
        if project.space:
            self.set_rows(svc.space_to_rows(svc.space_from_dict(project.space)))
        else:
            self.set_rows(svc.default_rows())

    # ----------------------------------------------------------------------------- space page
    def _build_space_page(self) -> QWidget:
        w = QWidget()
        self.space_table = QTableWidget(0, len(SPACE_COLUMNS))
        self.space_table.setHorizontalHeaderLabels(SPACE_COLUMNS)
        self.space_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.space_table.itemChanged.connect(lambda *_: self._space_edited())
        self.issues = QPlainTextEdit()
        self.issues.setReadOnly(True)
        self.issues.setMaximumHeight(110)
        add, rem, dflt, load, save = (
            QPushButton(t) for t in ("Add", "Remove", "Defaults", "Load JSON...", "Save JSON...")
        )
        add.clicked.connect(lambda: self.add_row())
        rem.clicked.connect(self.remove_row)
        dflt.clicked.connect(lambda: self.set_rows(svc.default_rows(self.mode_box.currentText())))
        load.clicked.connect(self.load_space)
        save.clicked.connect(self.save_space)
        btns = QHBoxLayout()
        for b in (add, rem, dflt, load, save):
            btns.addWidget(b)
        btns.addStretch(1)
        lay = QVBoxLayout(w)
        lay.addLayout(btns)
        lay.addWidget(self.space_table, 1)
        lay.addWidget(QLabel("Validation (geometry box, onset map):"))
        lay.addWidget(self.issues)
        return w

    def set_rows(self, rows: list[svc.SpaceRow]) -> None:
        self.space_table.blockSignals(True)
        self.space_table.setRowCount(0)
        for r in rows:
            self._append_row(r)
        self.space_table.blockSignals(False)
        self._space_edited()

    def _append_row(self, r: svc.SpaceRow) -> None:
        t = self.space_table
        i = t.rowCount()
        t.insertRow(i)
        t.setItem(i, 0, QTableWidgetItem(r.name))
        kind = QComboBox()
        kind.addItems(list(svc.distribution_kinds()))
        kind.setCurrentText(r.kind)
        kind.currentTextChanged.connect(lambda *_, c=kind: self._kind_changed(c))
        t.setCellWidget(i, 1, kind)
        t.setItem(i, 2, QTableWidgetItem(fmt_params(r.params)))
        role = QComboBox()
        role.addItems(list(svc.ROLES))
        role.setCurrentText(r.role)
        role.currentTextChanged.connect(lambda *_: self._space_edited())
        t.setCellWidget(i, 3, role)
        t.setItem(i, 4, QTableWidgetItem(r.unit))

    def _kind_changed(self, combo: QComboBox) -> None:
        for i in range(self.space_table.rowCount()):
            if self.space_table.cellWidget(i, 1) is combo:
                fields = svc.distribution_kinds()[combo.currentText()]
                item = self.space_table.item(i, 2)
                if not set(parse_safe(item.text())) == set(fields):
                    self.space_table.blockSignals(True)
                    item.setText(fmt_params({f: 0.0 if f != "sigma" else 1.0 for f in fields}))
                    self.space_table.blockSignals(False)
        self._space_edited()

    def add_row(self, row: svc.SpaceRow | None = None) -> None:
        self.space_table.blockSignals(True)
        self._append_row(row or svc.SpaceRow("Re", "uniform", {"lo": 10.0, "hi": 30.0}))
        self.space_table.blockSignals(False)
        self._space_edited()

    def remove_row(self) -> None:
        r = self.space_table.currentRow()
        if r >= 0:
            self.space_table.removeRow(r)
            self._space_edited()

    def rows(self) -> list[svc.SpaceRow]:
        t = self.space_table
        out = []
        for i in range(t.rowCount()):
            out.append(
                svc.SpaceRow(
                    t.item(i, 0).text().strip(),
                    t.cellWidget(i, 1).currentText(),
                    parse_params(t.item(i, 2).text()),
                    t.cellWidget(i, 3).currentText(),
                    t.item(i, 4).text(),
                )
            )
        return out

    def current_space(self) -> Any:
        """The ParameterSpace of the table (raises ValueError on invalid rows)."""
        return svc.rows_to_space(self.rows())

    def _space_edited(self) -> None:
        try:
            space = self.current_space()
            issues = svc.validate_space(space, self.mode_box.currentText())
        except Exception as exc:  # noqa: BLE001 - shown to the user
            self.issues.setPlainText(f"ERROR: invalid space: {exc}")
            return
        self.project.space = space.to_dict()
        notify(self.project, "space")
        self.issues.setPlainText(
            "\n".join(f"{i.severity.upper()}: {i.message}" for i in issues) or "OK: no issue found"
        )

    def load_space(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load parameter space", "", "JSON (*.json)")
        if path:
            self.set_rows(svc.space_to_rows(svc.space_from_json(path)))

    def save_space(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save parameter space", "", "JSON (*.json)")
        if path:
            svc.space_to_json(self.current_space(), path)

    # ---------------------------------------------------------------------------- design page
    def _build_design_page(self) -> QWidget:
        w = QWidget()
        self.kind_box = QComboBox()
        self.kind_box.addItems(list(svc.DESIGN_KINDS))
        self.kind_box.setCurrentText("lhs")
        self.n_spin = QSpinBox()
        self.n_spin.setRange(1, 1_000_000)
        self.n_spin.setValue(8)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2**30)
        self.restart_spin = QSpinBox()
        self.restart_spin.setRange(1, 1000)
        self.restart_spin.setValue(20)
        self.unit_check = QCheckBox("unit cube")
        self.gen_btn = QPushButton("Generate")
        self.gen_btn.clicked.connect(self.generate)
        self.pilot_btn = QPushButton("Pilot (3 runs)")
        self.pilot_btn.clicked.connect(self.run_pilot)
        self.cost_label = QLabel("")
        self.cost_label.setWordWrap(True)
        self.pair = MplCanvas(figsize=(6, 5))
        form = QFormLayout()
        form.addRow("Design", self.kind_box)
        form.addRow("n (base points / trajectories)", self.n_spin)
        form.addRow("Seed", self.seed_spin)
        form.addRow("LHS maximin restarts", self.restart_spin)
        side = QWidget()
        sl = QVBoxLayout(side)
        sl.addLayout(form)
        sl.addWidget(self.unit_check)
        row = QHBoxLayout()
        row.addWidget(self.gen_btn)
        row.addWidget(self.pilot_btn)
        sl.addLayout(row)
        sl.addWidget(self.cost_label)
        sl.addStretch(1)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(side)
        split.addWidget(self.pair)
        split.setStretchFactor(1, 3)
        QVBoxLayout(w).addWidget(split)
        self.unit_check.toggled.connect(lambda *_: self._draw_design())
        return w

    def generate(self) -> None:
        try:
            space = self.current_space()
            self.design = svc.generate_design(
                space,
                self.kind_box.currentText(),
                self.n_spin.value(),
                self.seed_spin.value(),
                self.restart_spin.value(),
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Design", str(exc))
            return
        self.project.designs["current"] = {
            "kind": self.design.kind,
            "n_runs": self.design.n_runs,
            "seed": self.design.seed,
        }
        notify(self.project, "design")
        self._draw_design()
        self.update_cost()
        self.n_runs_label.setText(f"{self.design.n_runs} runs in the current design")

    def _draw_design(self) -> None:
        if self.design is None:
            return
        d = self.design
        if self.unit_check.isChecked():
            X, names = d.U, d.varying
        else:
            X, names = d.X, d.names
        self.pair.draw_with(lambda fig: pdoe.plot_pair(fig, X, names))

    def update_cost(self) -> None:
        if self.design is None:
            return
        pilot = (
            self._last_cost.per_run_s
            if self._last_cost and "pilot" in self._last_cost.source
            else None
        )
        self._last_cost = svc.estimate_cost(
            self.design.n_runs,
            self.level_spin.value(),
            self.mode_box.currentText(),
            self.runner_spin.value(),
            per_run_s=pilot,
        )
        self.cost_label.setText(self._last_cost.text())

    def run_pilot(self) -> None:
        """Run the first 3 design rows (or the nominal point) as a timing pilot."""
        space = self.current_space()
        X = self.design.X[:3] if self.design is not None else space.nominal_array()[None]
        self._pilot_dir = tempfile.mkdtemp(prefix="uqfe_pilot_")
        self._pilot_job = self.bridge.pool.submit_campaign(
            svc.params_list(space, X),
            self.level_spin.value(),
            self.mode_box.currentText(),
            self._pilot_dir,
            None,
            "pilot",
        )
        self.cost_label.setText("pilot running...")

    # -------------------------------------------------------------------------------- run page
    def _build_run_page(self) -> QWidget:
        w = QWidget()
        self.mode_box = QComboBox()
        self.mode_box.addItems(["steady", "unsteady"])
        self.mode_box.currentTextChanged.connect(
            lambda *_: (self._space_edited(), self.update_cost())
        )
        self.level_spin = QSpinBox()
        self.level_spin.setRange(0, 4)
        self.level_spin.setValue(int(getattr(self.project.settings, "default_level", 0)))
        self.level_spin.valueChanged.connect(lambda *_: self.update_cost())
        self.runner_spin = QSpinBox()
        self.runner_spin.setRange(1, 64)
        self.runner_spin.setValue(int(getattr(self.project.settings, "n_runners", 2)))
        self.runner_spin.setToolTip(
            "Worker processes for this campaign (overrides the global setting)"
        )
        self.runner_spin.valueChanged.connect(lambda *_: self.update_cost())
        self.dir_edit = QLineEdit(str(Path(tempfile.gettempdir()) / "uqfe_campaign"))
        browse = QPushButton("...")
        browse.clicked.connect(self._browse_dir)
        self.n_runs_label = QLabel("no design yet")
        self.start_btn = QPushButton("Start")
        self.pause_btn = QPushButton("Pause")
        self.resume_btn = QPushButton("Resume")
        self.cancel_btn = QPushButton("Cancel")
        self.start_btn.clicked.connect(self.start)
        self.pause_btn.clicked.connect(self.pause)
        self.resume_btn.clicked.connect(self.resume)
        self.cancel_btn.clicked.connect(self.cancel)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.eta_label = QLabel("")
        self.run_table = RunTable(("id", "status", "hash", "wall_time"))
        self.hist = MplCanvas(figsize=(4, 3), toolbar=False)
        self._set_run_buttons(idle=True)
        top = QFormLayout()
        top.addRow("Mode", self.mode_box)
        top.addRow("Level", self.level_spin)
        top.addRow("Runners (this campaign)", self.runner_spin)
        d = QHBoxLayout()
        d.addWidget(self.dir_edit, 1)
        d.addWidget(browse)
        top.addRow("Study directory", d)
        top.addRow("Design", self.n_runs_label)
        btns = QHBoxLayout()
        for b in (self.start_btn, self.pause_btn, self.resume_btn, self.cancel_btn):
            btns.addWidget(b)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addLayout(top)
        ll.addLayout(btns)
        ll.addWidget(self.progress)
        ll.addWidget(self.eta_label)
        ll.addWidget(self.hist, 1)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.run_table)
        split.setStretchFactor(1, 2)
        QVBoxLayout(w).addWidget(split)
        return w

    def _browse_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Study directory", self.dir_edit.text())
        if d:
            self.dir_edit.setText(d)

    def _set_run_buttons(self, idle: bool = False, running: bool = False, paused: bool = False):
        self.start_btn.setEnabled(idle)
        self.pause_btn.setEnabled(running)
        self.resume_btn.setEnabled(paused)
        self.cancel_btn.setEnabled(running or paused)

    def _submit(self) -> None:
        a = self._run_args
        pool = self.bridge.pool
        if pool.n_runners != self.runner_spin.value():
            pool.set_n_runners(self.runner_spin.value())
        self._job = pool.submit_campaign(
            a["params"], a["level"], a["mode"], a["directory"], a.get("extra"), a["name"]
        )
        self.timer.start()
        self._set_run_buttons(running=True)

    def start(self) -> None:
        if self.design is None:
            self.generate()
        if self.design is None:
            return
        space = self.current_space()
        if any(
            i.severity == "error" for i in svc.validate_space(space, self.mode_box.currentText())
        ):
            QMessageBox.warning(self, "Campaign", "The parameter space has errors (see Space tab).")
            return
        d = self.dir_edit.text()
        level, mode = self.level_spin.value(), self.mode_box.currentText()
        svc.save_manifest(d, space, self.design.X, level, mode)
        svc.save_design(self.design, Path(d) / "design")
        self._run_args = {
            "params": svc.params_list(space, self.design.X),
            "level": level,
            "mode": mode,
            "directory": d,
            "name": f"campaign-{self.design.kind}",
        }
        self._paused = False
        self._submit()

    def pause(self) -> None:
        """Cancel the job; finished runs stay on disk so Resume continues the study."""
        if self._job:
            self._paused = True
            self.bridge.pool.cancel(self._job)
            self._set_run_buttons(paused=True)

    def resume(self) -> None:
        if self._run_args:
            self._paused = False
            self._submit()

    def cancel(self) -> None:
        if self._job:
            self._paused = False
            self.bridge.pool.cancel(self._job)
        self._set_run_buttons(idle=True)

    def refresh_runs(self) -> None:
        d = self.dir_edit.text()
        scan = svc.scan_study_dir(d)
        self.run_table.set_runs(
            [
                {"id": r["run_id"][:10], "status": r["status"], "hash": r["config_hash"][:10],
                 "wall_time": r["wall_time"]}
                for r in scan
            ]
        )  # fmt: skip
        counts = {s: 0 for s in pdoe.STATUS_COLORS}
        for r in scan:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        self.hist.draw_with(lambda fig: pdoe.plot_status_hist(fig, counts))

    def _on_job_status(self, info: Any) -> None:
        if info.job_id == self._job:
            self.progress.setValue(int(1000 * info.progress))
            eta = f", ETA {svc.format_duration(info.eta)}" if info.eta else ""
            self.eta_label.setText(
                f"{info.status}: {info.n_done}/{info.n_total} done, {info.n_failed} not OK{eta}"
            )
            if info.status in ("done", "failed", "cancelled"):
                self.timer.stop()
                self.refresh_runs()
                if not self._paused:
                    self._set_run_buttons(idle=True)

    def _on_job_result(self, job_id: str, payload: Any) -> None:
        if job_id == self._job and not self._paused:
            self.open_dataset(
                self.dir_edit.text(), name=f"campaign-{Path(self.dir_edit.text()).name}"
            )
        elif job_id == self._pilot_job:
            times = [r["wall_time"] for r in svc.scan_study_dir(self._pilot_dir)]
            times = [t for t in times if t == t]
            if times:
                self._last_cost = svc.estimate_cost(
                    self.design.n_runs if self.design else 1,
                    self.level_spin.value(),
                    self.mode_box.currentText(),
                    self.runner_spin.value(),
                    pilot_times=times,
                )
                self.cost_label.setText(self._last_cost.text())

    def _on_job_error(self, job_id: str, tb: str) -> None:
        if job_id in (self._job, self._pilot_job):
            self.eta_label.setText("error: " + tb.strip().splitlines()[-1])

    # ------------------------------------------------------------------------- dataset browser
    def _build_data_page(self) -> QWidget:
        w = QWidget()
        self.path_edit = QLineEdit()
        self.path_edit.setPlaceholderText("Study directory or Dataset file (.npz)")
        b1, b2, b3 = QPushButton("Open dir..."), QPushButton("Open file..."), QPushButton("Load")
        b1.clicked.connect(lambda: self._pick(True))
        b2.clicked.connect(lambda: self._pick(False))
        b3.clicked.connect(lambda: self.open_dataset(self.path_edit.text()))
        self.status_box = QComboBox()
        self.status_box.addItems(STATUSES)
        self.status_box.currentTextChanged.connect(lambda *_: self._fill_table())
        self.x_box, self.y_box = QComboBox(), QComboBox()
        self.x_box.currentTextChanged.connect(lambda *_: self._draw_scatter())
        self.y_box.currentTextChanged.connect(lambda *_: self._draw_scatter())
        self.ds_label = QLabel("")
        self.data_table = RunTable(("run", "status"))
        self.scatter = MplCanvas(figsize=(5, 3.5))
        self.send_btn = QPushButton("Send selected row to Case / Results")
        self.send_btn.clicked.connect(self.send_row)
        top = QHBoxLayout()
        for x in (self.path_edit, b1, b2, b3):
            top.addWidget(x, 1 if x is self.path_edit else 0)
        sel = QHBoxLayout()
        for lab, box in (("status", self.status_box), ("x", self.x_box), ("y", self.y_box)):
            sel.addWidget(QLabel(lab))
            sel.addWidget(box)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addLayout(sel)
        rl.addWidget(self.scatter, 1)
        rl.addWidget(self.send_btn)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(self.data_table)
        split.addWidget(right)
        lay = QVBoxLayout(w)
        lay.addLayout(top)
        lay.addWidget(self.ds_label)
        lay.addWidget(split, 1)
        return w

    def _pick(self, directory: bool) -> None:
        if directory:
            p = QFileDialog.getExistingDirectory(self, "Study directory")
        else:
            p, _ = QFileDialog.getOpenFileName(self, "Dataset", "", "Dataset (*.npz)")
        if p:
            self.path_edit.setText(p)
            self.open_dataset(p)

    def open_dataset(self, path: str, name: str | None = None) -> None:
        """Load a Study directory / Dataset file in a background thread (read-only)."""
        self.ds_label.setText(f"loading {path} ...")
        self._loading_name = name or Path(path).stem or Path(path).name
        run_in_thread(
            svc.open_dataset,
            path,
            on_result=lambda ds, p=path: self.set_dataset(ds, p),
            on_error=lambda tb: self.ds_label.setText(
                "load failed: " + tb.strip().splitlines()[-1]
            ),
        )

    def set_dataset(self, ds: Any, path: str = "") -> None:
        self.dataset = ds
        self.dataset_name = getattr(self, "_loading_name", "") or "dataset"
        if path:
            self.project.datasets[self.dataset_name] = path
            notify(self.project, "dataset")
            self.dataset_changed.emit(self.dataset_name)
        cols = svc.dataset_columns(ds)
        for box in (self.x_box, self.y_box):
            box.blockSignals(True)
            box.clear()
            box.addItems(cols)
            box.blockSignals(False)
        if cols:
            self.x_box.setCurrentIndex(0)
            self.y_box.setCurrentIndex(
                len(ds.param_names) if len(cols) > len(ds.param_names) else 0
            )
        counts = svc.status_counts(ds)
        self.ds_label.setText(
            f"{self.dataset_name}: {len(ds)} runs  "
            + ", ".join(f"{k}={v}" for k, v in counts.items() if v)
        )
        self._fill_table()
        self._draw_scatter()

    def _status_filter(self) -> list[str] | None:
        s = self.status_box.currentText()
        return None if s == "all" else [s]

    def _fill_table(self) -> None:
        if self.dataset is None:
            return
        cols = svc.dataset_columns(self.dataset)[:8]
        head, rows = svc.dataset_table(self.dataset, cols, self._status_filter())
        self._table_rows = rows
        self.data_table.columns = head
        self.data_table.setColumnCount(len(head))
        self.data_table.setHorizontalHeaderLabels(head)
        self.data_table.set_runs([dict(zip(head, r, strict=True)) for r in rows])

    def _draw_scatter(self) -> None:
        ds = self.dataset
        if ds is None or not self.x_box.currentText() or not self.y_box.currentText():
            return
        xn, yn = self.x_box.currentText(), self.y_box.currentText()
        x, y = svc.dataset_column(ds, xn), svc.dataset_column(ds, yn)
        self.scatter.draw_with(lambda fig: pdoe.plot_scatter_xy(fig, x, y, xn, yn, ds.status))

    def send_row(self) -> None:
        r = self.data_table.currentRow()
        if self.dataset is None or r < 0:
            return
        filtered = svc.filter_status(self.dataset, self._status_filter())
        p = svc.row_params(filtered, r)
        self.project.case["params"] = p
        notify(self.project, "case")
        self.row_sent.emit(p)

    def shutdown(self) -> None:
        self.timer.stop()


def parse_safe(text: str) -> dict[str, float]:
    try:
        return parse_params(text)
    except ValueError:
        return {}


def create_tab(window: Any) -> CampaignTab:
    tab = CampaignTab(window.project, window.bridge)
    case = getattr(window, "case_tab", None)
    if case is not None and hasattr(case, "form"):

        def _send(p: dict) -> None:
            try:
                case.form.set_values(p)
                window.tabs.setCurrentWidget(case)
            except Exception:  # noqa: BLE001 - best effort hand-over to the Case tab
                pass

        tab.row_sent.connect(_send)
    return tab
