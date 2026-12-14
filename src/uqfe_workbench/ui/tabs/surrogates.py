"""Surrogates tab (plan section 4.4): data selection, model settings, background fit + validation,
interactive predictor with solver comparison, sensitivity sub-panel, save into the Project.

All numerics live in ``services.surrogates`` / ``services.campaign``; fits run through
``ui.jobs.run_in_thread`` (plain-Python service calls, results delivered on the GUI thread).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from uqfe_workbench.services import campaign as csvc
from uqfe_workbench.services import surrogates as svc
from uqfe_workbench.services.plotting import surrogates as psur
from uqfe_workbench.ui.jobs import run_in_thread
from uqfe_workbench.ui.widgets.mpl_canvas import MplCanvas

SLIDER_STEPS = 1000


def _table(headers: list[str]) -> QTableWidget:
    t = QTableWidget(0, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def _fill(t: QTableWidget, rows: list[list[Any]]) -> None:
    t.setRowCount(len(rows))
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            t.setItem(i, j, QTableWidgetItem(f"{v:.4g}" if isinstance(v, float) else str(v)))
    t.resizeColumnsToContents()


def fit_and_validate(
    ds: Any,
    outputs: list[str],
    field_name: str,
    s: svc.ScalarSettings,
    fs: svc.FieldSettings,
    k: int,
    test: Any,
    space: Any,
) -> dict[str, Any]:
    """Background job: fit the scalar models and/or the field surrogate, then validate."""
    out: dict[str, Any] = {"scalar": None, "field": None, "val": {}, "fval": None}
    if outputs:
        out["scalar"] = svc.fit_scalars(ds, outputs, s, space=space)
        out["val"] = svc.validate_scalars(ds, outputs, s, k=k, test=test, space=space)
    if field_name:
        out["field"] = svc.fit_field(ds, fs, space=space)
        out["fval"] = svc.validate_field(ds, fs, k=min(k, max(2, len(ds) // 2)), space=space)
    return out


class SurrogatesTab(QWidget):
    def __init__(self, project: Any, bridge: Any, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.project, self.bridge = project, bridge
        self.ds: Any = None
        self.test_ds: Any = None
        self.rec: Any = None  # scalar SurrogateRecord
        self.frec: Any = None  # field SurrogateRecord
        self.val: dict[str, Any] = {}
        self.fval: Any = None
        self._tri: tuple[Any, Any] | None = None
        self._solver_job: str | None = None
        self._solver_rec: Any = None
        self._sliders: dict[str, QSlider] = {}
        self._slider_labels: dict[str, QLabel] = {}
        self._busy = False
        self._ds_path = ""
        self._space_used = False

        left = self._build_left()
        self.views = QTabWidget()
        self.views.addTab(self._build_validation(), "Validation")
        self.views.addTab(self._build_predictor(), "Predictor")
        self.views.addTab(self._build_sensitivity(), "Sensitivity")
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.views)
        split.setStretchFactor(1, 3)
        QVBoxLayout(self).addWidget(split)
        bridge.job_result.connect(self._on_job_result)
        self.refresh_datasets()
        project.subscribe(self._on_project)

    # ------------------------------------------------------------------------------- left side
    def _build_left(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        g = QGroupBox("Data")
        f = QFormLayout(g)
        self.ds_box = QComboBox()
        self.ds_box.setEditable(True)
        load = QPushButton("Load")
        load.clicked.connect(lambda: self.load_dataset(self.ds_box.currentText()))
        browse = QPushButton("...")
        browse.clicked.connect(self._browse)
        row = QHBoxLayout()
        row.addWidget(self.ds_box, 1)
        row.addWidget(browse)
        row.addWidget(load)
        f.addRow("Dataset", row)
        self.ds_info = QLabel("")
        self.ds_info.setWordWrap(True)
        f.addRow(self.ds_info)
        self.out_list = QListWidget()
        self.out_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self.out_list.setMaximumHeight(110)
        f.addRow("Scalar outputs", self.out_list)
        self.field_box = QComboBox()
        self.field_box.addItem("(none)")
        f.addRow("Field output", self.field_box)
        self.k_spin = QSpinBox()
        self.k_spin.setRange(2, 50)
        self.k_spin.setValue(5)
        f.addRow("CV folds", self.k_spin)
        self.test_edit = QLineEdit()
        self.test_edit.setPlaceholderText("optional separate test dataset (.npz or study dir)")
        f.addRow("Test dataset", self.test_edit)
        lay.addWidget(g)

        g = QGroupBox("Scalar model")
        f = QFormLayout(g)
        self.kind_box = QComboBox()
        self.kind_box.addItems(list(svc.KINDS))
        self.kernel_box = QComboBox()
        self.kernel_box.addItems(["matern52", "rbf"])
        self.ard_check = QCheckBox("ARD")
        self.ard_check.setChecked(True)
        self.mean_box = QComboBox()
        self.mean_box.addItems(["constant", "linear", "zero"])
        self.noise_edit = QLineEdit("fit")
        self.noise_edit.setToolTip('"fit", a nugget ratio (e.g. 1e-6) or "none"')
        self.restart_spin = QSpinBox()
        self.restart_spin.setRange(1, 50)
        self.restart_spin.setValue(3)
        self.degree_edit = QLineEdit("auto")
        self.q_spin = QDoubleSpinBox()
        self.q_spin.setRange(0.1, 1.0)
        self.q_spin.setSingleStep(0.1)
        self.q_spin.setValue(1.0)
        self.method_box = QComboBox()
        self.method_box.addItems(["ls", "omp"])
        rows = [
            ("Kind", self.kind_box),
            ("GP kernel", self.kernel_box),
            ("", self.ard_check),
            ("GP mean", self.mean_box),
            ("GP noise", self.noise_edit),
            ("Restarts", self.restart_spin),
            ("PCE degree", self.degree_edit),
            ("PCE q-norm", self.q_spin),
            ("PCE method", self.method_box),
        ]
        for lab, wd in rows:
            f.addRow(lab, wd)
        lay.addWidget(g)

        g = QGroupBox("Field surrogate (weighted POD)")
        f = QFormLayout(g)
        self.energy_spin = QDoubleSpinBox()
        self.energy_spin.setDecimals(6)
        self.energy_spin.setRange(0.5, 1.0)
        self.energy_spin.setValue(0.999)
        self.modes_spin = QSpinBox()
        self.modes_spin.setRange(0, 100)
        self.modes_spin.setSpecialValueText("by energy")
        self.level_spin = QSpinBox()
        self.level_spin.setRange(-1, 4)
        self.level_spin.setValue(int(getattr(self.project.settings, "default_level", 0)))
        self.level_spin.setToolTip("Mesh level of the FE-mass weights (-1: Euclidean norm)")
        f.addRow("Energy threshold", self.energy_spin)
        f.addRow("n_modes", self.modes_spin)
        f.addRow("FE level", self.level_spin)
        lay.addWidget(g)

        self.fit_btn = QPushButton("Fit + validate")
        self.fit_btn.clicked.connect(self.fit)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.name_edit = QLineEdit("surrogate1")
        save = QPushButton("Save into Project")
        save.clicked.connect(self.save_to_project)
        lay.addWidget(self.fit_btn)
        lay.addWidget(self.status)
        row = QHBoxLayout()
        row.addWidget(self.name_edit, 1)
        row.addWidget(save)
        lay.addLayout(row)
        lay.addStretch(1)
        return w

    def _on_project(self, topic: str) -> None:
        if topic == "dataset":
            self.refresh_datasets()

    def refresh_datasets(self) -> None:
        cur = self.ds_box.currentText()
        self.ds_box.clear()
        self.ds_box.addItems(list(self.project.datasets))
        if cur:
            self.ds_box.setEditText(cur)

    def _browse(self) -> None:
        p, _ = QFileDialog.getOpenFileName(self, "Dataset", "", "Dataset (*.npz)")
        if not p:
            p = QFileDialog.getExistingDirectory(self, "Study directory")
        if p:
            self.ds_box.setEditText(p)
            self.load_dataset(p)

    def load_dataset(self, name_or_path: str) -> None:
        path = self.project.datasets.get(name_or_path, name_or_path)
        self._ds_path = str(path)
        self.ds_info.setText(f"loading {path} ...")
        run_in_thread(
            csvc.open_dataset,
            path,
            True,
            on_result=self.set_dataset,
            on_error=lambda tb: self.ds_info.setText("load failed: " + tb.strip().splitlines()[-1]),
        )

    def set_dataset(self, ds: Any) -> None:
        self.ds = ds
        self.out_list.clear()
        self.out_list.addItems(list(ds.scalars))
        self.field_box.clear()
        self.field_box.addItems(["(none)", *ds.fields])
        counts = csvc.status_counts(ds)
        self.ds_info.setText(
            f"{len(ds)} runs ({counts['OK']} OK); inputs: {', '.join(svc.varying_inputs(ds))}"
        )
        if self.out_list.count():
            self.out_list.item(0).setSelected(True)
        self._build_sliders(ds)

    def settings(self) -> svc.ScalarSettings:
        noise: Any = self.noise_edit.text().strip()
        noise = None if noise.lower() == "none" else (noise if noise == "fit" else float(noise))
        deg: Any = self.degree_edit.text().strip()
        return svc.ScalarSettings(
            kind=self.kind_box.currentText(),
            kernel=self.kernel_box.currentText(),
            ard=self.ard_check.isChecked(),
            mean=self.mean_box.currentText(),
            noise=noise,
            n_restarts=self.restart_spin.value(),
            degree="auto" if deg == "auto" else int(deg),
            q=self.q_spin.value(),
            method=self.method_box.currentText(),
        )

    def field_settings(self) -> svc.FieldSettings:
        lvl = self.level_spin.value()
        return svc.FieldSettings(
            self.field_box.currentText() if self.field_box.currentIndex() > 0 else "",
            self.energy_spin.value(),
            self.modes_spin.value() or None,
            self.settings(),
            None if lvl < 0 else lvl,
        )

    def _space(self) -> Any:
        return csvc.space_from_dict(self.project.space)

    # ------------------------------------------------------------------------------------ fit
    def fit(self) -> None:
        if self.ds is None or self._busy:
            return
        outputs = [i.text() for i in self.out_list.selectedItems()]
        fs = self.field_settings()
        if not outputs and not fs.field:
            self.status.setText("select at least one output")
            return
        test = None
        if self.test_edit.text().strip():
            test = csvc.open_dataset(self.test_edit.text().strip())
        space = self._space()
        if space is not None:  # restrict to inputs that exist in the dataset
            names = set(self.ds.param_names)
            if not set(space.names) <= names:
                space = None
        self._space_used = space is not None
        self._busy = True
        self.fit_btn.setEnabled(False)
        self.status.setText("fitting ...")
        run_in_thread(
            fit_and_validate,
            self.ds,
            outputs,
            fs.field,
            self.settings(),
            fs,
            self.k_spin.value(),
            test,
            space,
            on_result=self._fit_done,
            on_error=self._fit_failed,
        )

    def _fit_failed(self, tb: str) -> None:
        self._busy = False
        self.fit_btn.setEnabled(True)
        self.status.setText("fit failed: " + tb.strip().splitlines()[-1])

    def _fit_done(self, res: dict[str, Any]) -> None:
        self._busy = False
        self.fit_btn.setEnabled(True)
        self.rec, self.frec, self.val, self.fval = (
            res["scalar"],
            res["field"],
            res["val"],
            res["fval"],
        )
        done = [*(self.rec.outputs if self.rec else [])]
        done += [self.frec.field_name] if self.frec else []
        self.status.setText("fitted: " + ", ".join(done))
        self._show_validation()
        self._build_sliders(self.ds)
        self.sob_out.clear()
        if self.rec:
            self.sob_out.addItems(self.rec.outputs)
        self.predict()

    # ------------------------------------------------------------------------------ validation
    def _build_validation(self) -> QWidget:
        w = QWidget()
        self.metrics = _table(["output", "Q2", "RMSE", "cov68", "cov95", "source"])
        self.hypers = _table(["output", "item", "value"])
        self.val_out = QComboBox()
        self.val_out.currentTextChanged.connect(lambda *_: self._draw_val())
        self.val_view = QComboBox()
        self.val_view.addItems(
            ["parity", "residuals", "POD energy", "mode maps", "field error map"]
        )
        self.val_view.currentTextChanged.connect(lambda *_: self._draw_val())
        self.lc_btn = QPushButton("Learning curve")
        self.lc_btn.clicked.connect(self.learning_curve)
        self.val_canvas = MplCanvas(figsize=(6, 4))
        tables = QSplitter(Qt.Orientation.Vertical)
        tables.addWidget(self.metrics)
        tables.addWidget(self.hypers)
        top = QHBoxLayout()
        for x in (QLabel("output"), self.val_out, QLabel("view"), self.val_view, self.lc_btn):
            top.addWidget(x)
        top.addStretch(1)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.addLayout(top)
        rl.addWidget(self.val_canvas, 1)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(tables)
        split.addWidget(right)
        split.setStretchFactor(1, 2)
        QVBoxLayout(w).addWidget(split)
        return w

    def _show_validation(self) -> None:
        rows = [
            [o, v["q2"], v["rmse"], v["coverage68"], v["coverage95"], v["source"]]
            for o, v in self.val.items()
        ]
        if self.fval is not None:
            fv = self.fval
            label = self.frec.field_name + " (field, W-norm)"
            rows.append([label, fv["q2_w"], fv["rmse_w"], fv["coverage68"], fv["coverage95"], "cv"])
        _fill(self.metrics, rows)
        hy = [
            [r["output"], r["item"], r["value"]]
            for r in (svc.hyper_table(self.rec) if self.rec else [])
        ]
        if self.frec is not None:
            pe = svc.pod_energy(self.frec)
            hy += [
                [self.frec.field_name, "n_modes", pe["n_modes"]],
                [self.frec.field_name, "energy", pe["explained"]],
            ]
        _fill(self.hypers, hy)
        self.val_out.blockSignals(True)
        self.val_out.clear()
        self.val_out.addItems(list(self.val))
        self.val_out.blockSignals(False)
        self._draw_val()

    def _triangulation(self) -> tuple[Any, Any] | None:
        if self.frec is None or self.frec.level is None:
            return None
        if self._tri is None:
            self._tri = svc.field_triangulation(self.frec.level, self.frec.field_name)
        return self._tri

    def _draw_val(self) -> None:
        view, out = self.val_view.currentText(), self.val_out.currentText()
        c = self.val_canvas
        if view in ("parity", "residuals"):
            v = self.val.get(out)
            if v is None:
                return
            if view == "parity":
                c.draw_with(lambda fig: psur.plot_parity(fig, v["y"], v["mean"], v["std"], out))
            else:
                c.draw_with(lambda fig: psur.plot_residual_hist(fig, v["z"]))
        elif self.frec is not None:
            if view == "POD energy":
                pe = svc.pod_energy(self.frec)
                c.draw_with(lambda fig: psur.plot_pod_energy(fig, pe["cumulative"], pe["n_modes"]))
                return
            tri = self._triangulation()
            if tri is None:
                return
            if view == "mode maps":
                modes = svc.pod_modes(self.frec)
                c.draw_with(lambda fig: psur.plot_mode_maps(fig, tri[0], tri[1], modes))
            elif self.fval is not None:
                err = self.fval["err_node_rms"]
                c.draw_with(
                    lambda fig: psur.plot_field_map(
                        fig, tri[0], tri[1], err, "CV RMS error", cmap="magma"
                    )
                )

    def learning_curve(self) -> None:
        out = self.val_out.currentText()
        if self.ds is None or not out:
            return
        self.status.setText("learning curve ...")
        run_in_thread(
            svc.learning_curve_scalar,
            self.ds,
            out,
            self.settings(),
            on_result=lambda lc: (
                self.val_canvas.draw_with(lambda fig: psur.plot_learning_curve(fig, lc)),
                self.status.setText("learning curve done"),
            ),
            on_error=lambda tb: self.status.setText(
                "learning curve failed: " + tb.strip().splitlines()[-1]
            ),
        )

    # --------------------------------------------------------------------------- predictor
    def _build_predictor(self) -> QWidget:
        w = QWidget()
        self.slider_box = QFormLayout()
        self.pred_table = _table(["output", "mean", "std", "95 % low", "95 % high", "solver"])
        self.std_check = QCheckBox("show predictive std map")
        self.std_check.toggled.connect(lambda *_: self.predict())
        self.compare_btn = QPushButton("Compare with solver")
        self.compare_btn.clicked.connect(self.compare_with_solver)
        self.pred_canvas = MplCanvas(figsize=(6, 3.5))
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.addLayout(self.slider_box)
        ll.addWidget(self.std_check)
        ll.addWidget(self.compare_btn)
        ll.addWidget(self.pred_table)
        split = QSplitter(Qt.Orientation.Horizontal)
        split.addWidget(left)
        split.addWidget(self.pred_canvas)
        split.setStretchFactor(1, 2)
        QVBoxLayout(w).addWidget(split)
        return w

    def _build_sliders(self, ds: Any) -> None:
        names = svc.varying_inputs(ds)
        if names == list(self._sliders):
            return
        while self.slider_box.rowCount():
            self.slider_box.removeRow(0)
        self._sliders.clear()
        self._slider_labels.clear()
        self._box_lo, self._box_hi = {}, {}
        lo, hi = svc.input_bounds(ds, names, None)
        for n, a, b in zip(names, lo, hi, strict=True):
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, SLIDER_STEPS)
            s.setValue(SLIDER_STEPS // 2)
            lab = QLabel()
            self._sliders[n], self._slider_labels[n] = s, lab
            self._box_lo[n], self._box_hi[n] = float(a), float(b)
            s.valueChanged.connect(lambda *_: self.predict())
            row = QHBoxLayout()
            row.addWidget(s, 1)
            row.addWidget(lab)
            self.slider_box.addRow(n, row)

    def point(self) -> dict[str, float]:
        out = {}
        for n, s in self._sliders.items():
            lo, hi = self._box_lo[n], self._box_hi[n]
            out[n] = lo + (hi - lo) * s.value() / SLIDER_STEPS
            self._slider_labels[n].setText(f"{out[n]:.4g}")
        return out

    def predict(self) -> None:
        x = self.point()
        rows = []
        if self.rec is not None:
            for o, p in svc.predict_scalars(self.rec, x).items():
                rows.append([o, p["mean"], p["std"], p["lo"], p["hi"], self._solver_value(o)])
        _fill(self.pred_table, rows)
        tri = self._triangulation()
        if self.frec is not None and tri is not None:
            pr = svc.predict_field(self.frec, x)
            std = pr["std"] if self.std_check.isChecked() else None
            self.pred_canvas.draw_with(
                lambda fig: psur.plot_mean_std_maps(fig, tri[0], tri[1], pr["mean"], std)
            )

    def _solver_value(self, name: str) -> str:
        r = self._solver_rec
        if r is not None and name in getattr(r, "scalars", {}):
            return f"{r.scalars[name]:.4g}"
        return ""

    def compare_with_solver(self) -> None:
        """Submit one solver run at the slider point (other parameters from the Case tab)."""
        params = {**self.project.case.get("params", {}), **self.point()}
        case = self.project.case
        level = int(case.get("level", self.project.settings.default_level))
        mode = str(case.get("mode", "steady"))
        self.status.setText("solver run submitted ...")
        self._solver_job = self.bridge.pool.submit_single(
            params, level, mode, case.get("extra"), "surrogate-compare"
        )

    def _on_job_result(self, job_id: str, payload: Any) -> None:
        if job_id != self._solver_job:
            return
        rec = payload
        if isinstance(payload, str) and hasattr(self.bridge.pool, "result"):
            rec = self.bridge.pool.result(job_id)
        self._solver_rec = rec
        self.status.setText("solver run finished")
        self.predict()
        tri = self._triangulation()
        fl = getattr(rec, "fields", {}) or {}
        if self.frec is not None and tri is not None and self.frec.field_name in fl:
            pr = svc.predict_field(self.frec, self.point())
            truth = fl[self.frec.field_name]
            self.pred_canvas.draw_with(lambda fig: _compare_fig(fig, tri, pr["mean"], truth))

    # ------------------------------------------------------------------------- sensitivity
    def _build_sensitivity(self) -> QWidget:
        w = QWidget()
        self.sob_out = QComboBox()
        self.sob_n = QSpinBox()
        self.sob_n.setRange(16, 100000)
        self.sob_n.setValue(256)
        self.sob_btn = QPushButton("Sobol on surrogate")
        self.sob_btn.clicked.connect(self.run_sobol)
        self.morris_r = QSpinBox()
        self.morris_r.setRange(2, 1000)
        self.morris_r.setValue(10)
        self.morris_btn = QPushButton("Morris from dataset")
        self.morris_btn.clicked.connect(self.run_morris)
        self.map_btn = QPushButton("Sobol maps (field)")
        self.map_btn.clicked.connect(self.run_sobol_map)
        self.sens_canvas = MplCanvas(figsize=(6, 4))
        self.sens_label = QLabel("")
        top = QHBoxLayout()
        for x in (QLabel("output"), self.sob_out, QLabel("n"), self.sob_n, self.sob_btn,
                  QLabel("r"), self.morris_r, self.morris_btn, self.map_btn):  # fmt: skip
            top.addWidget(x)
        top.addStretch(1)
        lay = QVBoxLayout(w)
        lay.addLayout(top)
        lay.addWidget(self.sens_label)
        lay.addWidget(self.sens_canvas, 1)
        return w

    def _fail(self, what: str, tb: str) -> None:
        self.sens_label.setText(f"{what} failed: " + tb.strip().splitlines()[-1])

    def _sobol_done(self, r: Any) -> None:
        names = self.rec.inputs
        self.sens_canvas.draw_with(
            lambda fig: psur.plot_sobol_bars(fig, names, r.S, r.ST, r.S_conf, r.ST_conf)
        )
        n_eval = self.sob_n.value() * (len(names) + 2)
        self.sens_label.setText(f"Sobol on surrogate ({n_eval} evaluations)")

    def run_sobol(self) -> None:
        o = self.sob_out.currentText()
        if self.rec is None or not o:
            self.sens_label.setText("fit a scalar surrogate first")
            return
        self.sens_label.setText("computing Sobol indices ...")
        run_in_thread(
            svc.sobol_on_surrogate,
            self.rec,
            o,
            self.sob_n.value(),
            on_result=self._sobol_done,
            on_error=lambda tb: self._fail("Sobol", tb),
        )

    def _morris_done(self, res: Any) -> None:
        names, m = res
        self.sens_canvas.draw_with(
            lambda fig: psur.plot_morris(fig, names, m.mu_star, m.sigma, m.mu_star_conf)
        )
        self.sens_label.setText("Morris screening")

    def run_morris(self) -> None:
        sel = self.out_list.selectedItems()
        o = self.sob_out.currentText() or (sel[0].text() if sel else "")
        if self.ds is None or not o:
            return
        run_in_thread(
            svc.morris_from_dataset,
            self.ds,
            o,
            self.morris_r.value(),
            self._space(),
            on_result=self._morris_done,
            on_error=lambda tb: self._fail("Morris", tb),
        )

    def _map_done(self, m: Any, tri: Any) -> None:
        self.sens_canvas.draw_with(
            lambda fig: psur.plot_sobol_maps(fig, tri[0], tri[1], m["ST"], m["inputs"], "ST")
        )
        self.sens_label.setText("total Sobol index maps")

    def run_sobol_map(self) -> None:
        tri = self._triangulation()
        if self.frec is None or tri is None:
            self.sens_label.setText("fit a field surrogate first")
            return
        self.sens_label.setText("computing per-node Sobol maps ...")
        run_in_thread(
            svc.field_sobol_map,
            self.frec,
            min(self.sob_n.value(), 128),
            on_result=lambda m: self._map_done(m, tri),
            on_error=lambda tb: self._fail("Sobol map", tb),
        )

    # ------------------------------------------------------------------------- persistence
    def save_to_project(self) -> None:
        """Store the fitted surrogate(s) as project records (format: ``svc.project_records``)."""
        name = self.name_edit.text().strip() or "surrogate"
        if self.rec is None and self.frec is None:
            return
        space = self.project.space if self._space_used else None
        recs = svc.project_records(
            name, self.rec, self.frec, self._ds_path, self.settings().seed, space
        )
        for key, record in recs.items():
            if self.project.root:
                p = Path(self.project.root) / "surrogates" / f"{key}.pkl"
                svc.save_surrogate(record["record"], p)
                record["path"] = str(p)
            self.project.surrogates[key] = record
        self.project.notify("surrogate")
        self.status.setText(f"saved {', '.join(map(repr, recs))} in the project")


def _compare_fig(fig: Any, tri: Any, pred: Any, truth: Any) -> None:
    fig.clear()
    axs = fig.subplots(1, 3)
    psur.plot_field_map(fig, tri[0], tri[1], pred, "surrogate", ax=axs[0])
    psur.plot_field_map(fig, tri[0], tri[1], truth, "solver", ax=axs[1])
    psur.plot_field_map(
        fig, tri[0], tri[1], abs(pred - truth), "|difference|", ax=axs[2], cmap="magma"
    )


def create_tab(window: Any) -> SurrogatesTab:
    tab = SurrogatesTab(window.project, window.bridge)
    camp = next((window.tabs.widget(i) for i in range(window.tabs.count())
                 if hasattr(window.tabs.widget(i), "dataset_changed")), None)  # fmt: skip
    if camp is not None:
        camp.dataset_changed.connect(lambda *_: tab.refresh_datasets())
    return tab
