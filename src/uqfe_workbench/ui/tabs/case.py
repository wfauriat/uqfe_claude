"""Case tab: set up and run one case (plan section 4.1).

Parameter form + mode / level + solver options + live geometry / inflow / mesh preview (debounced,
computed in a thread) + presets + Run / Cancel + progress + live C_L(t) for unsteady runs. The run
goes through ``RunnerBridge.pool`` (``services.runners``); the resulting RunRecord is stored in the
Project and :attr:`run_finished` is emitted (the main window switches to Results).
"""

from __future__ import annotations

import ast
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from uqfe_workbench.ui.jobs import call_flex, default_services, first_attr, run_in_thread
from uqfe_workbench.ui.widgets.mpl_canvas import MplCanvas
from uqfe_workbench.ui.widgets.param_form import ParamForm, entry_get

UNSTEADY_ONLY = ("dt", "t_end")


def parameter_table(case_svc: Any) -> list[Any]:
    """The declarative parameter table of ``services.case`` (attribute or function)."""
    for n in ("PARAMETERS", "PARAMETER_TABLE", "PARAM_TABLE", "PARAMS"):
        v = getattr(case_svc, n, None)
        if v:
            return list(v.values()) if isinstance(v, dict) else list(v)
    for n in ("parameter_table", "parameters", "param_table"):
        fn = getattr(case_svc, n, None)
        if callable(fn):
            return list(fn())
    raise AttributeError("services.case exposes no parameter table")


def preset_table(case_svc: Any) -> dict[str, Any]:
    v = getattr(case_svc, "PRESETS", None)
    if v is None and callable(getattr(case_svc, "presets", None)):
        v = case_svc.presets()
    if isinstance(v, (list, tuple)):
        v = {str(entry_get(p, "name")): p for p in v}
    return dict(v or {})


class CaseTab(QWidget):
    run_finished = Signal(str)  # run id stored in project.runs

    def __init__(self, project: Any, bridge: Any, parent: QWidget | None = None, services=None):
        super().__init__(parent)
        self.project, self.bridge = project, bridge
        self.svc = services or default_services()
        self.case = self.svc.case
        self._job: str | None = None
        self._preview_seq = 0
        self._cl_t: list[float] = []
        self._cl_v: list[float] = []
        self._messages: list[str] = []
        self._case_at_run: dict[str, Any] = {}

        # --- controls
        # Re and U_max are alternative inflow parametrisations: the form exposes U_max only.
        self.form = ParamForm(
            [e for e in parameter_table(self.case) if entry_get(e, "name") != "Re"]
        )
        self.mode_box = QComboBox()
        self.mode_box.addItems(["steady", "unsteady"])
        self.level_box = QSpinBox()
        self.level_box.setRange(0, 4)
        self.level_box.setValue(int(getattr(project.settings, "default_level", 0)))
        self.level_box.setToolTip("Mesh refinement level (0 = coarsest, fastest)")
        self.preset_box = QComboBox()
        self.preset_box.addItem("Presets...")
        self._presets = preset_table(self.case)
        self.preset_box.addItems(list(self._presets))
        self.extra_edit = QPlainTextEdit()
        self.extra_edit.setPlaceholderText("{'tol': 1e-8, 'K': 3}   (config.extra, Python literal)")
        self.extra_edit.setMaximumHeight(70)
        self.extra_group = QGroupBox("Solver options (config.extra)")
        self.extra_group.setCheckable(True)
        self.extra_group.setChecked(False)
        QVBoxLayout(self.extra_group).addWidget(self.extra_edit)
        self.extra_edit.setVisible(False)
        self.extra_group.toggled.connect(self.extra_edit.setVisible)
        self.mesh_check = QCheckBox("Mesh overlay")
        self.snap_check = QCheckBox("Record snapshots")
        self.snap_check.setToolTip(
            "Store field frames (u, p) for the animation in the Results tab (unsteady only)."
        )
        self.snap_mode = QComboBox()
        self.snap_mode.addItems(["period", "uniform"])
        self.snap_mode.setToolTip(
            "period: frames over the last measured period (seamless loop); "
            "uniform: frames over the whole run"
        )
        self.snap_n = QSpinBox()
        self.snap_n.setRange(2, 200)
        self.snap_n.setValue(48)
        self.snap_row = QWidget()
        sr = QHBoxLayout(self.snap_row)
        sr.setContentsMargins(0, 0, 0, 0)
        for w in (self.snap_check, self.snap_mode, QLabel("n"), self.snap_n):
            sr.addWidget(w)
        sr.addStretch(1)
        self.run_btn = QPushButton("Run")
        self.run_btn.setObjectName("run_btn")
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("cancel_btn")
        self.cancel_btn.setEnabled(False)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)

        left = QWidget()
        lv = QVBoxLayout(left)
        row = QHBoxLayout()
        row.addWidget(QLabel("Mode"))
        row.addWidget(self.mode_box)
        row.addWidget(QLabel("Level"))
        row.addWidget(self.level_box)
        row.addWidget(self.preset_box, 1)
        lv.addLayout(row)
        lv.addWidget(self.form)
        lv.addWidget(self.extra_group)
        lv.addWidget(self.snap_row)
        lv.addWidget(self.mesh_check)
        btns = QHBoxLayout()
        btns.addWidget(self.run_btn)
        btns.addWidget(self.cancel_btn)
        lv.addLayout(btns)
        lv.addWidget(self.progress)
        lv.addWidget(self.status_label)
        lv.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)

        self.preview = MplCanvas(figsize=(6, 3))
        self.cl_plot = MplCanvas(figsize=(6, 2), toolbar=False)
        self.cl_plot.setVisible(False)
        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(self.preview, 3)
        rv.addWidget(self.cl_plot, 1)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(scroll)
        split.addWidget(right)
        split.setSizes([380, 700])
        QHBoxLayout(self).addWidget(split)

        # --- debounce timers
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(150)
        self._preview_timer.timeout.connect(self._update_preview)
        self._cl_timer = QTimer(self)
        self._cl_timer.setSingleShot(True)
        self._cl_timer.setInterval(200)
        self._cl_timer.timeout.connect(self._draw_cl)

        # --- wiring
        self.form.changed.connect(self._on_changed)
        self.mode_box.currentTextChanged.connect(self._on_mode)
        self.level_box.valueChanged.connect(self._on_changed)
        self.mesh_check.toggled.connect(self._on_changed)
        self.preset_box.activated.connect(self._apply_preset)
        self.run_btn.clicked.connect(self.start_run)
        self.cancel_btn.clicked.connect(self.cancel_run)
        for sig, slot in (
            (bridge.job_progress, self._on_progress),
            (bridge.job_status, self._on_status),
            (bridge.job_result, self._on_result),
            (bridge.job_error, self._on_error),
        ):
            sig.connect(slot)
        self._on_mode(self.mode_box.currentText())

    # -- state ---------------------------------------------------------------------------------
    @property
    def mode(self) -> str:
        return self.mode_box.currentText()

    @property
    def level(self) -> int:
        return int(self.level_box.value())

    def _run_params(self) -> dict[str, float]:
        """Form values relevant to the current mode (dt, t_end only for unsteady runs)."""
        return {
            k: v
            for k, v in self.form.values().items()
            if self.mode == "unsteady" or k not in UNSTEADY_ONLY
        }

    def case_dict(self) -> dict[str, Any]:
        return {
            "params": self._run_params(),
            "level": self.level,
            "mode": self.mode,
            "extra": self._extra_with_snapshots(),
        }

    def _extra(self) -> dict[str, Any]:
        txt = self.extra_edit.toPlainText().strip()
        if not txt:
            return {}
        val = ast.literal_eval(txt)
        if not isinstance(val, dict):
            raise ValueError("solver options must be a dict literal")
        return val

    def _extra_with_snapshots(self) -> dict[str, Any]:
        ex = dict(self._extra())
        if self.mode == "unsteady" and self.snap_check.isChecked():
            ex["snapshots"] = {
                "mode": self.snap_mode.currentText(),
                "n": self.snap_n.value(),
                "dtype": "float32",
            }
        return ex

    def _on_mode(self, mode: str) -> None:
        names = [n for n in self.form.names() if mode == "unsteady" or n not in UNSTEADY_ONLY]
        self.form.set_enabled_params(names)
        self.cl_plot.setVisible(mode == "unsteady")
        self.snap_row.setVisible(mode == "unsteady")
        self._on_changed()

    def _on_changed(self, *_a: Any) -> None:
        try:
            derived = call_flex(self.case.derived, self._run_params())
            self.form.set_derived({k: v for k, v in derived.items() if k in ("Re", "U_mean")})
        except Exception:  # noqa: BLE001
            self.form.set_derived(None)
        self._messages = []
        try:
            self._messages = list(
                call_flex(self.case.validate, self._run_params(), level=self.level, mode=self.mode)
                or []
            )
        except Exception as exc:  # noqa: BLE001
            self._messages = [str(exc)]
        try:
            self._extra()
        except Exception as exc:  # noqa: BLE001
            self._messages.append(f"solver options: {exc}")
        self.form.set_messages(self._messages)
        regime = getattr(self.case, "regime", None)
        if regime is not None:
            try:
                self.form.set_regime(call_flex(regime, self._run_params()))
            except Exception:  # noqa: BLE001
                self.form.set_regime(None)
        self.run_btn.setEnabled(not self._messages and self._job is None)
        self._preview_timer.start()

    def _apply_preset(self, idx: int) -> None:
        if idx <= 0:
            return
        p = self._presets[self.preset_box.itemText(idx)]
        params = first_attr(p, ("params", "values"), None)
        if params is None:
            params = {k: v for k, v in dict(p).items() if k in self.form.names()}
        self.apply_case(
            {
                "params": params,
                "level": entry_get(p, "level"),
                "mode": entry_get(p, "mode"),
                "extra": entry_get(p, "extra"),
            }
        )

    def apply_case(self, case: dict[str, Any]) -> None:
        """Load params / level / mode / extra into the form (also used for 'campaign row')."""
        if case.get("mode") in ("steady", "unsteady"):
            self.mode_box.setCurrentText(case["mode"])
        if case.get("level") is not None:
            self.level_box.setValue(int(case["level"]))
        if case.get("extra") is not None:
            self.extra_edit.setPlainText(repr(dict(case["extra"])) if case["extra"] else "")
        self.form.set_values(case.get("params") or {})

    # -- preview -------------------------------------------------------------------------------
    def _update_preview(self) -> None:
        self._preview_seq += 1
        seq = self._preview_seq
        params, level, mesh = self._run_params(), self.level, self.mesh_check.isChecked()
        if self._messages:  # invalid geometry: nothing to draw
            self.preview.draw_with(lambda fig: fig.text(0.5, 0.5, "invalid input", ha="center"))
            return

        def work() -> Any:
            return call_flex(self.case.preview_geometry, params, level, with_mesh=mesh)

        def done(preview: Any) -> None:
            if seq != self._preview_seq:
                return  # stale
            fn = self.svc.fields.plot_geometry_preview
            self.preview.draw_with(
                lambda fig: call_flex(
                    fn, fig, preview, show_mesh=mesh, mesh=mesh, mesh_overlay=mesh
                )
            )

        run_in_thread(work, on_result=done, on_error=self._log_error)

    def _log_error(self, tb: str) -> None:
        self.status_label.setText(tb.strip().splitlines()[-1] if tb.strip() else "error")
        self._emit_log("ERROR", tb)

    def _emit_log(self, level: str, msg: str) -> None:
        self.bridge.log_record.emit({"level": level, "name": "ui.case", "msg": msg, "pid": 0})

    # -- run -----------------------------------------------------------------------------------
    def start_run(self) -> str | None:
        if self._job is not None or self._messages:
            return None
        try:
            case = self.case_dict()
        except Exception as exc:  # noqa: BLE001
            self.status_label.setText(str(exc))
            return None
        self._cl_t, self._cl_v = [], []
        self.progress.setValue(0)
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        try:
            self._job = self.bridge.pool.submit_single(
                case["params"],
                case["level"],
                case["mode"],
                case["extra"] or None,
                name=f"case L{case['level']} {case['mode']}",
            )
        except Exception:  # noqa: BLE001
            import traceback

            self._reset_run_ui()
            self._log_error(traceback.format_exc())
            return None
        self._case_at_run = case
        self.status_label.setText(f"Running job {self._job} ...")
        return self._job

    def cancel_run(self) -> None:
        if self._job is not None:
            self.bridge.pool.cancel(self._job)
            self.status_label.setText("Cancelling ...")

    def _reset_run_ui(self) -> None:
        self._job = None
        self.cancel_btn.setEnabled(False)
        self.run_btn.setEnabled(not self._messages)

    def _on_progress(self, job_id: str, payload: Any) -> None:
        if job_id != self._job or not isinstance(payload, dict):
            return
        t = payload.get("t")
        t_end = self._case_at_run["params"].get("t_end")
        if t is not None and t_end:
            self.progress.setValue(int(1000 * min(1.0, float(t) / float(t_end))))
        if t is not None and payload.get("C_L") is not None:
            self._cl_t.append(float(t))
            self._cl_v.append(float(payload["C_L"]))
            if not self._cl_timer.isActive():
                self._cl_timer.start()

    def _draw_cl(self) -> None:
        t, v = list(self._cl_t), list(self._cl_v)

        def fn(fig: Any) -> None:
            ax = fig.add_subplot(111)
            ax.plot(t, v, lw=1)
            ax.set_xlabel("t")
            ax.set_ylabel("C_L")
            ax.grid(alpha=0.3)

        self.cl_plot.draw_with(fn)

    def _on_status(self, info: Any) -> None:
        if getattr(info, "job_id", None) != self._job:
            return
        if info.status in ("running", "queued"):
            self.progress.setValue(int(1000 * float(info.progress)))
            if info.message:
                self.status_label.setText(str(info.message))
        elif info.status in ("failed", "cancelled"):
            self.status_label.setText(f"Job {info.job_id} {info.status}. {info.message}")
            self._reset_run_ui()

    def _on_error(self, job_id: str, tb: str) -> None:
        if job_id != self._job:
            return
        self.status_label.setText("Run failed: " + (tb.strip().splitlines() or ["?"])[-1])
        self._emit_log("ERROR", tb)
        self._reset_run_ui()

    def _on_result(self, job_id: str, _payload: Any) -> None:
        if job_id != self._job:
            return
        try:
            rec = self.bridge.pool.result(job_id)
        except Exception:  # noqa: BLE001
            import traceback

            self._log_error(traceback.format_exc())
            self._reset_run_ui()
            return
        run_id = job_id
        self.project.runs[run_id] = rec
        self.project.case = dict(self._case_at_run)
        self.progress.setValue(1000)
        ok = getattr(rec, "ok", True)
        name = getattr(rec, "status_name", "ok")
        self.status_label.setText(
            f"Run {run_id} done." if ok else f"Run {run_id} finished with status {name} (failure)."
        )
        self._reset_run_ui()
        for topic in ("case", "run"):
            self.project.notify(topic)
        self.run_finished.emit(run_id)
