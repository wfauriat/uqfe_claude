"""Calibration tab (plan section 4.5): observations, model, engines, views, coverage, save.

Signature ``CalibrationTab(project, bridge, parent=None)``. Everything numerical goes through
``uqfe_workbench.services.calibration`` (run on a QThreadPool via ``ui.jobs.run_in_thread``); the
plots come from ``services.plotting.calibration`` and are drawn into ``MplCanvas`` widgets.
Surrogates are read from ``project.surrogates`` and the parameter space from ``project.space``.
A field map needs a field surrogate and node coordinates (``coords`` key of its record or
``project.case["field_coords"]``).
"""

from __future__ import annotations

import ast
import threading
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from uqfe_workbench.services import calibration as svc
from uqfe_workbench.services.plotting import calibration as plots
from uqfe_workbench.ui.jobs import run_in_thread
from uqfe_workbench.ui.widgets.mpl_canvas import MplCanvas

OBS_COLS = ("observable", "value", "noise std", "surrogate", "column")
PAR_COLS = ("parameter", "role", "calibrate", "fixed value", "prior")
DIAG_COLS = ("parameter", "mean", "sd", "2.5%", "97.5%", "MCSE", "ESS", "R-hat", "accept")


def _dspin(value: float = 0.0, lo: float = -1e12, hi: float = 1e12) -> QDoubleSpinBox:
    s = QDoubleSpinBox()
    s.setDecimals(6)
    s.setRange(lo, hi)
    s.setValue(float(value))
    return s


def _parse_floats(text: str, k: int) -> np.ndarray | None:
    text = text.strip()
    if not text:
        return None
    v = np.array([float(t) for t in text.replace(";", ",").split(",") if t.strip()])
    return np.broadcast_to(v, (k,)).copy() if v.size in (1, k) else None


class CalibrationTab(QWidget):
    def __init__(self, project: Any, bridge: Any = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.project, self.bridge = project, bridge
        self.obs: svc.ObservationSet | None = None
        self.model: svc.CalibrationModel | None = None
        self.result: svc.CalibrationResult | None = None
        self.coverage: svc.CoverageResult | None = None
        self._cancel = threading.Event()
        self._busy = False
        self._space_rows: list[dict[str, Any]] = []

        # ---- observations
        self.obs_table = QTableWidget(0, len(OBS_COLS))
        self.obs_table.setHorizontalHeaderLabels(OBS_COLS)
        self.obs_table.setMinimumHeight(120)
        b_add, b_del = QPushButton("Add row"), QPushButton("Remove row")
        b_load, b_save = QPushButton("Load CSV"), QPushButton("Save CSV")
        b_add.clicked.connect(lambda: self.add_obs_row())
        b_del.clicked.connect(self._remove_obs_row)
        b_load.clicked.connect(self._load_csv)
        b_save.clicked.connect(self._save_csv)
        row1 = QHBoxLayout()
        for b in (b_add, b_del, b_load, b_save):
            row1.addWidget(b)
        self.theta_edit = QLineEdit()
        self.theta_edit.setPlaceholderText("true theta, e.g. a=1.0, b=0.5")
        self.src_box = QComboBox()
        self.src_box.addItems(["surrogate", "solver"])
        self.level_spin, self.train_spin = QSpinBox(), QSpinBox()
        self.level_spin.setRange(0, 5)
        self.level_spin.setValue(1)
        self.train_spin.setRange(0, 5)
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 10**6)
        self.noise_spin = _dspin(0.01, 1e-12)
        self.gen_btn = QPushButton("Generate synthetic")
        self.gen_btn.clicked.connect(self.generate_synthetic)
        row2 = QHBoxLayout()
        for w in (
            QLabel("source"), self.src_box, QLabel("level"), self.level_spin,
            QLabel("train level"), self.train_spin, QLabel("seed"), self.seed_spin,
            QLabel("noise std"), self.noise_spin, self.gen_btn,
        ):  # fmt: skip
            row2.addWidget(w)
        self.obs_msg = QLabel("")
        self.obs_msg.setWordWrap(True)
        g_obs = QGroupBox("Observations")
        lo = QVBoxLayout(g_obs)
        lo.addWidget(self.obs_table)
        lo.addLayout(row1)
        lo.addWidget(self.theta_edit)
        lo.addLayout(row2)
        lo.addWidget(self.obs_msg)

        # ---- model
        self.par_table = QTableWidget(0, len(PAR_COLS))
        self.par_table.setHorizontalHeaderLabels(PAR_COLS)
        self.par_table.setMinimumHeight(120)
        self.var_check = QCheckBox("include surrogate predictive variance")
        self.var_check.setChecked(True)
        self.bias_mean_edit, self.bias_var_edit = QLineEdit(), QLineEdit()
        self.bias_mean_edit.setPlaceholderText("discretisation bias mean (1 value or one per obs.)")
        self.bias_var_edit.setPlaceholderText("discretisation bias variance")
        self.field_box = QComboBox()
        g_mod = QGroupBox("Model")
        lm = QVBoxLayout(g_mod)
        for w in (self.par_table, self.var_check, self.bias_mean_edit, self.bias_var_edit):
            lm.addWidget(w)
        rf = QHBoxLayout()
        rf.addWidget(QLabel("field surrogate"))
        rf.addWidget(self.field_box, 1)
        lm.addLayout(rf)

        # ---- engine
        self.engine_box = QComboBox()
        self.engine_box.addItems(svc.ENGINES)
        self.engine_box.currentTextChanged.connect(self._load_default_settings)
        self.settings_edit = QPlainTextEdit()
        self.settings_edit.setMaximumHeight(90)
        self.discard_spin = _dspin(0.2, 0.0, 0.9)
        self.run_btn, self.cancel_btn = QPushButton("Run"), QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.run_btn.clicked.connect(self.run)
        self.cancel_btn.clicked.connect(self.cancel)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        g_eng = QGroupBox("Engine")
        le = QVBoxLayout(g_eng)
        r = QHBoxLayout()
        for w in (self.engine_box, QLabel("burn-in shade/discard"), self.discard_spin,
                  self.run_btn, self.cancel_btn):  # fmt: skip
            r.addWidget(w)
        le.addLayout(r)
        le.addWidget(self.settings_edit)
        le.addWidget(self.progress)
        le.addWidget(self.status)

        # ---- coverage + save
        self.cov_n = QSpinBox()
        self.cov_n.setRange(5, 2000)
        self.cov_n.setValue(30)
        self.cov_btn = QPushButton("Run coverage experiment")
        self.cov_btn.clicked.connect(self.run_coverage)
        self.name_edit = QLineEdit("calibration1")
        self.save_btn = QPushButton("Save to project")
        self.save_btn.clicked.connect(self.save_to_project)
        g_cov = QGroupBox("Coverage / save")
        lc = QHBoxLayout(g_cov)
        for w in (QLabel("truths"), self.cov_n, self.cov_btn, self.name_edit, self.save_btn):
            lc.addWidget(w)

        left = QWidget()
        ll = QVBoxLayout(left)
        for g in (g_obs, g_mod, g_eng, g_cov):
            ll.addWidget(g)
        ll.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)

        # ---- views
        self.views = QTabWidget()
        self.canvases = {k: MplCanvas() for k in ("traces", "corner", "predictive", "field",
                                                   "coverage", "rhat")}  # fmt: skip
        self.diag_table = QTableWidget(0, len(DIAG_COLS))
        self.diag_table.setHorizontalHeaderLabels(DIAG_COLS)
        dv = QWidget()
        dl = QVBoxLayout(dv)
        dl.addWidget(self.diag_table, 2)
        dl.addWidget(self.canvases["rhat"], 3)
        self.views.addTab(self.canvases["traces"], "Traces")
        self.views.addTab(self.canvases["corner"], "Corner")
        self.views.addTab(dv, "Diagnostics")
        self.views.addTab(self.canvases["predictive"], "Predictive")
        self.views.addTab(self.canvases["field"], "Field map")
        self.views.addTab(self.canvases["coverage"], "Coverage")

        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(scroll)
        split.addWidget(self.views)
        split.setStretchFactor(1, 1)
        QHBoxLayout(self).addWidget(split)

        self._load_default_settings(self.engine_box.currentText())
        project.subscribe(self._on_project)
        self.refresh()

    # ---------------------------------------------------------------- project plumbing
    def _on_project(self, topic: str) -> None:
        if topic in ("space", "surrogate", "calibration"):
            self.refresh()

    def refresh(self) -> None:
        """Re-read the space and the stored surrogates (keeps user entries where possible)."""
        names = list(self.project.surrogates)
        self._space_rows = svc.space_info(self.project.space)
        old = {self.par_table.item(i, 0).text(): i for i in range(self.par_table.rowCount())}
        state = {n: (self._chk(i).isChecked(), self._fix(i).value()) for n, i in old.items()}
        self.par_table.setRowCount(len(self._space_rows))
        for i, r in enumerate(self._space_rows):
            for j, txt in enumerate((r["name"], r["role"])):
                it = QTableWidgetItem(txt)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.par_table.setItem(i, j, it)
            chk = QCheckBox()
            chk.setChecked(state.get(r["name"], (r["role"] in ("uncertain", "calibrated"), 0))[0])
            self.par_table.setCellWidget(i, 2, chk)
            self.par_table.setCellWidget(i, 3, _dspin(state.get(r["name"], (0, r["nominal"]))[1]))
            it = QTableWidgetItem(f"{r['kind']} (mean {r['mean']:.4g}, sd {r['std']:.4g})")
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.par_table.setItem(i, 4, it)
        for i in range(self.obs_table.rowCount()):
            self._fill_sur_combo(self.obs_table.cellWidget(i, 3), names)
        cur = self.field_box.currentText()
        self.field_box.clear()
        self.field_box.addItems(["(none)", *names])
        if cur in names:
            self.field_box.setCurrentText(cur)

    def _chk(self, i: int) -> QCheckBox:
        return self.par_table.cellWidget(i, 2)

    def _fix(self, i: int) -> QDoubleSpinBox:
        return self.par_table.cellWidget(i, 3)

    @staticmethod
    def _fill_sur_combo(box: QComboBox, names: list[str]) -> None:
        cur = box.currentText()
        box.clear()
        box.addItems(names)
        if cur in names:
            box.setCurrentText(cur)

    # ---------------------------------------------------------------- observations
    def add_obs_row(self, name: str = "", value: float = 0.0, noise: float = 0.01) -> None:
        i = self.obs_table.rowCount()
        self.obs_table.insertRow(i)
        self.obs_table.setItem(i, 0, QTableWidgetItem(name))
        self.obs_table.setCellWidget(i, 1, _dspin(value))
        self.obs_table.setCellWidget(i, 2, _dspin(noise, 1e-12))
        box = QComboBox()
        self._fill_sur_combo(box, list(self.project.surrogates))
        self.obs_table.setCellWidget(i, 3, box)
        col = QSpinBox()
        col.setRange(0, 999)
        self.obs_table.setCellWidget(i, 4, col)

    def _remove_obs_row(self) -> None:
        r = self.obs_table.currentRow()
        if r >= 0:
            self.obs_table.removeRow(r)

    def set_observations(self, obs: svc.ObservationSet) -> None:
        self.obs = obs
        self.obs_table.setRowCount(0)
        for n, v, s in zip(obs.names, obs.values, obs.noise_std, strict=True):
            self.add_obs_row(n, float(v), float(s))
        if obs.theta_true:
            self.theta_edit.setText(", ".join(f"{k}={v:.6g}" for k, v in obs.theta_true.items()))
        self.obs_msg.setText(
            f"source: {obs.source}, level {obs.level}, seed {obs.seed}"
            + ("\n" + "\n".join(obs.warnings) if obs.warnings else "")
        )

    def read_observations(self) -> svc.ObservationSet:
        names, vals, sds = [], [], []
        for i in range(self.obs_table.rowCount()):
            names.append(self.obs_table.item(i, 0).text().strip())
            vals.append(self.obs_table.cellWidget(i, 1).value())
            sds.append(self.obs_table.cellWidget(i, 2).value())
        if not names or not all(names):
            raise ValueError("define named observables first")
        prev = self.obs
        obs = svc.ObservationSet(names, np.array(vals), np.array(sds), "manual")
        if prev is not None and prev.names == names and np.allclose(prev.values, obs.values):
            obs.source, obs.theta_true, obs.level = prev.source, prev.theta_true, prev.level
            obs.seed, obs.train_level, obs.warnings = prev.seed, prev.train_level, prev.warnings
        obs.theta_true = self._read_theta() or obs.theta_true
        return obs

    def _read_theta(self) -> dict[str, float] | None:
        t = self.theta_edit.text().strip()
        if not t:
            return None
        return {k.strip(): float(v) for k, v in (p.split("=") for p in t.split(","))}

    def _load_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load observations", "", "CSV (*.csv)")
        if path:
            self.set_observations(svc.observations_from_csv(path))

    def _save_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save observations", "", "CSV (*.csv)")
        if path:
            svc.observations_to_csv(self.read_observations(), path)

    def _assignment(self, names: list[str]) -> dict[str, tuple[str, int | None]]:
        out = {}
        for i in range(self.obs_table.rowCount()):
            sn = self.obs_table.cellWidget(i, 3).currentText()
            if not sn:
                raise ValueError("assign a surrogate to every observable")
            out[names[i]] = (sn, self.obs_table.cellWidget(i, 4).value())
        return out

    def generate_synthetic(self) -> None:
        """Synthetic observations (true theta + chosen level + Gaussian noise), in a thread."""
        try:
            names = [
                self.obs_table.item(i, 0).text().strip() for i in range(self.obs_table.rowCount())
            ]
            theta = self._read_theta()
            if not names or not theta:
                raise ValueError("give observable names (table) and a true theta")
            parts = {
                "space": self.project.space,
                "records": dict(self.project.surrogates),
                "assignment": self._assignment(names),
            }
            kw = {
                "theta_true": theta, "names": names, "noise_std": self.noise_spin.value(),
                "seed": self.seed_spin.value(), "source": self.src_box.currentText(),
                "level": self.level_spin.value(), "train_level": self.train_spin.value(),
            }  # fmt: skip
        except Exception as e:  # noqa: BLE001
            self.obs_msg.setText(f"error: {e}")
            return
        self.obs_msg.setText("generating synthetic observations...")
        run_in_thread(
            svc.make_synthetic,
            parts,
            on_result=self.set_observations,
            on_error=lambda tb: self.obs_msg.setText(tb.strip().splitlines()[-1]),
            **kw,
        )

    # ---------------------------------------------------------------- model + engines
    def build_model(self) -> svc.CalibrationModel:
        obs = self.read_observations()
        calibrated, fixed = [], {}
        for i, r in enumerate(self._space_rows):
            if self._chk(i).isChecked():
                calibrated.append(r["name"])
            else:
                fixed[r["name"]] = self._fix(i).value()
        k = len(obs.names)
        fs = self.field_box.currentText()
        fs = None if fs in ("", "(none)") else fs
        coords = None
        if fs:
            rec = self.project.surrogates[fs]
            coords = rec.get("coords") if isinstance(rec, dict) else getattr(rec, "coords", None)
            coords = coords if coords is not None else self.project.case.get("field_coords")
        return svc.assemble_model(
            self.project.space, dict(self.project.surrogates), obs,
            self._assignment(obs.names), calibrated, fixed, self.var_check.isChecked(),
            _parse_floats(self.bias_mean_edit.text(), k),
            _parse_floats(self.bias_var_edit.text(), k), fs,
            None if coords is None else np.asarray(coords, float),
        )  # fmt: skip

    def _load_default_settings(self, engine: str) -> None:
        self.settings_edit.setPlainText(repr(svc.DEFAULT_SETTINGS[engine]))

    def _read_settings(self) -> dict[str, Any]:
        return dict(ast.literal_eval(self.settings_edit.toPlainText() or "{}"))

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        for b in (self.run_btn, self.cov_btn, self.save_btn):
            b.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)
        if not busy:
            self.progress.setValue(100)

    def _on_progress(self, info: Any) -> None:
        f, msg = info
        self.progress.setValue(int(100 * f))
        self.status.setText(msg)

    def _on_error(self, tb: str) -> None:
        self._set_busy(False)
        last = tb.strip().splitlines()[-1]
        self.status.setText("cancelled" if "CalibrationCancelled" in last else f"error: {last}")

    def run(self) -> None:
        if self._busy:
            return
        try:
            model, engine, st = (
                self.build_model(),
                self.engine_box.currentText(),
                self._read_settings(),
            )
        except Exception as e:  # noqa: BLE001
            self.status.setText(f"error: {e}")
            return
        self.model, self._cancel = model, threading.Event()
        cancel = self._cancel

        def job(progress=None):
            def prog(f, m):
                progress((f, m))

            return svc.run_calibration(model, engine, st, progress=prog, cancel=cancel)

        self._set_busy(True)
        self.progress.setValue(0)
        run_in_thread(
            job, on_result=self._on_result, on_error=self._on_error, on_progress=self._on_progress
        )

    def cancel(self) -> None:
        self._cancel.set()
        self.status.setText("cancelling...")

    def _on_result(self, res: svc.CalibrationResult) -> None:
        self.result = res
        self._set_busy(False)
        self.status.setText(
            f"{res.engine}: {res.flat.shape[0]} samples, {res.n_evals} evaluations, "
            f"{res.wall_time:.1f} s"
        )
        self.update_views()

    # ---------------------------------------------------------------- views
    def update_views(self) -> None:
        res, model = self.result, self.model
        if res is None or model is None:
            return
        names, truth = res.param_names, model.theta_true_vector()
        disc = self.discard_spin.value()
        lap = res.laplace
        c = self.canvases
        if res.samples is not None:
            c["traces"].draw_with(lambda f: plots.trace_plot(res.samples, names, disc, truth, f))
        else:
            c["traces"].clear()
        lm, lc = (lap.mean, lap.cov) if lap is not None else (None, None)
        c["corner"].draw_with(
            lambda f: plots.corner_plot(res.flat, names, model.prior_pdfs(), truth, lm, lc, fig=f)
        )
        rows = svc.diagnostics_table(res, disc)
        self._fill_diag(rows)
        c["rhat"].draw_with(
            lambda f: plots.rhat_ess_plot(
                names, [r["rhat"] for r in rows], [r["ess"] for r in rows], fig=f
            )
        )
        pp = svc.posterior_predictive(model, res.flat)
        c["predictive"].draw_with(
            lambda f: plots.predictive_plot(
                pp.names, pp.observed, pp.noise_std, pp.mean, pp.lo, pp.hi, f
            )
        )
        if model.field_surrogate is not None and model.field_coords is not None:
            mu, sd = svc.field_predictive(model, res.flat)
            c["field"].draw_with(lambda f: plots.field_map_plot(model.field_coords, mu, sd, "", f))
        else:
            c["field"].clear()

    def _fill_diag(self, rows: list[dict[str, Any]]) -> None:
        t = self.diag_table
        t.setRowCount(len(rows))
        for i, r in enumerate(rows):
            vals = [r["name"]] + [
                f"{r[k]:.4g}"
                for k in (
                    "mean",
                    "sd",
                    "q2.5",
                    "q97.5",
                    "mcse",
                    "ess",
                    "rhat",
                    "acceptance",
                )  # fmt: skip
            ]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                if r["flag"] and j == 7:
                    it.setBackground(QBrush(QColor("#d9534f")))
                    it.setForeground(QBrush(QColor("white")))
                t.setItem(i, j, it)

    # ---------------------------------------------------------------- coverage + save
    def run_coverage(self) -> None:
        if self._busy:
            return
        try:
            model, st = self.build_model(), self._read_settings()
            engine = self.engine_box.currentText()
        except Exception as e:  # noqa: BLE001
            self.status.setText(f"error: {e}")
            return
        engine = "laplace" if engine == "smc" else engine
        seed, n = int(st.get("seed", 0) or 0), self.cov_n.value()
        truths = model.prior_sample(n, np.random.default_rng(seed + 12345))
        self.model, self._cancel = model, threading.Event()
        cancel = self._cancel

        def job(progress=None):
            return svc.coverage_experiment(
                model, truths, None, engine, st, seed=seed, cancel=cancel,
                progress=lambda f, m: progress((f, m)),
            )  # fmt: skip

        self._set_busy(True)
        run_in_thread(
            job,
            on_result=self._on_coverage,
            on_error=self._on_error,
            on_progress=self._on_progress,
        )

    def _on_coverage(self, cov: svc.CoverageResult) -> None:
        self.coverage = cov
        self._set_busy(False)
        self.status.setText(f"coverage over {cov.n_truths} truths ({cov.engine})")
        self.canvases["coverage"].draw_with(
            lambda f: plots.coverage_plot(
                cov.levels, cov.empirical, cov.ci_lo, cov.ci_hi, cov.param_names, f
            )
        )
        self.views.setCurrentWidget(self.canvases["coverage"])

    def save_to_project(self) -> None:
        if self.result is None or self.model is None:
            self.status.setText("nothing to save: run a calibration first")
            return
        name = self.name_edit.text().strip() or "calibration"
        context = None
        try:
            assignment = self._assignment(self.model.obs.names)
            fs = self.field_box.currentText()
            fs = None if fs in ("", "(none)") else fs
            used = {a[0] for a in assignment.values()} | ({fs} if fs else set())
            specs = {n: self.project.surrogates[n]["spec"] for n in used}
            context = {
                "space": self.project.space, "assignment": assignment, "specs": specs,
                "field_surrogate": fs,
            }  # fmt: skip
        except Exception:  # noqa: BLE001 - records without a refit spec: no exported script
            context = None
        self.project.calibrations[name] = svc.calibration_record(
            name, self.model, self.result, self.coverage, context
        )
        self.project.notify("calibration")
        self.status.setText(f"saved calibration {name!r}")
