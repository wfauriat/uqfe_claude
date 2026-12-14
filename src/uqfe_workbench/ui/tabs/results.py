"""Results tab: single-run visualiser (plan section 4.2).

Field map (contour + isolines, streamlines, mesh overlay, zoom presets, colour map, symmetric /
auto limits), forces (steady values; unsteady histories + C_L spectrum), QoI table with DFG
pass / fail colouring, line profile (typed or clicked points), exports (PNG/SVG, CSV, npz).
All data extraction and plotting is delegated to ``services.results`` / ``services.plotting``.
"""

from __future__ import annotations

import csv
import traceback
from collections.abc import Mapping
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from uqfe_workbench.ui.jobs import call_flex, default_services, first_attr
from uqfe_workbench.ui.theme import status_colour
from uqfe_workbench.ui.widgets.mpl_canvas import MplCanvas
from uqfe_workbench.ui.widgets.player import SnapshotPlayer

CMAPS = ("viridis", "RdBu_r", "coolwarm", "magma", "turbo", "gray")
ZOOMS = ("full", "near obstacle", "wake")


def _get(obj: Any, *names: str, default: Any = None) -> Any:
    return first_attr(obj, tuple(names), default)


class ResultsTab(QWidget):
    def __init__(
        self, project: Any, bridge: Any = None, parent: QWidget | None = None, services: Any = None
    ):
        super().__init__(parent)
        self.project, self.bridge = project, bridge
        self.svc = services or default_services()
        self.run_id: str | None = None
        self._tri: Any = None
        self._profile_pts: list[tuple[float, float]] = []

        self.run_box = QComboBox()
        self.field_box = QComboBox()
        self.cmap_box = QComboBox()
        self.cmap_box.addItems(CMAPS)
        self.limits_box = QComboBox()
        self.limits_box.addItems(["auto", "symmetric"])
        self.zoom_box = QComboBox()
        self.zoom_box.addItems(ZOOMS)
        self.iso_check = QCheckBox("Isolines")
        self.mesh_check = QCheckBox("Mesh")
        self.stream_check = QCheckBox("Streamlines")
        bar = QHBoxLayout()
        for lab, w in (
            ("Run", self.run_box),
            ("Field", self.field_box),
            ("Cmap", self.cmap_box),
            ("Limits", self.limits_box),
            ("Zoom", self.zoom_box),
        ):
            bar.addWidget(QLabel(lab))
            bar.addWidget(w)
        for w in (self.iso_check, self.mesh_check, self.stream_check):
            bar.addWidget(w)
        bar.addStretch(1)

        self.field_canvas = MplCanvas(figsize=(7, 3.2))
        self.forces_canvas = MplCanvas(figsize=(7, 3.5))
        self.profile_canvas = MplCanvas(figsize=(5, 3))
        self.qoi_table = QTableWidget(0, 4)
        self.qoi_table.setHorizontalHeaderLabels(["QoI", "Value", "DFG reference", "Check"])
        self.qoi_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.qoi_table.verticalHeader().setVisible(False)
        self.qoi_table.horizontalHeader().setStretchLastSection(True)
        self.info_label = QLabel("No run yet.")
        self.info_label.setWordWrap(True)

        # line-profile tool
        self.pt_spins = {k: QDoubleSpinBox() for k in ("x0", "y0", "x1", "y1")}
        defaults = {"x0": 0.25, "y0": 0.2, "x1": 2.2, "y1": 0.2}
        pform = QFormLayout()
        row0, row1 = QHBoxLayout(), QHBoxLayout()
        for k, row in (("x0", row0), ("y0", row0), ("x1", row1), ("y1", row1)):
            sp = self.pt_spins[k]
            sp.setRange(-10, 10)
            sp.setDecimals(4)
            sp.setSingleStep(0.05)
            sp.setValue(defaults[k])
            row.addWidget(QLabel(k))
            row.addWidget(sp)
        pform.addRow("P0", row0)
        pform.addRow("P1", row1)
        self.profile_btn = QPushButton("Plot profile")
        self.click_check = QCheckBox("Pick points by clicking the map (2 clicks)")
        pbox = QGroupBox("Line profile")
        pl = QVBoxLayout(pbox)
        pl.addLayout(pform)
        pl.addWidget(self.click_check)
        pl.addWidget(self.profile_btn)
        pl.addWidget(self.profile_canvas, 1)

        self.csv_btn = QPushButton("Export CSV...")
        self.npz_btn = QPushButton("Export fields (npz)...")
        self.png_btn = QPushButton("Save figure (PNG/SVG)...")
        exp = QHBoxLayout()
        for b in (self.png_btn, self.csv_btn, self.npz_btn):
            exp.addWidget(b)
        exp.addStretch(1)

        tabs = QTabWidget()
        tabs.addTab(self.field_canvas, "Field")
        tabs.addTab(self.forces_canvas, "Forces")
        tabs.addTab(pbox, "Profile")
        self.player = SnapshotPlayer()
        tabs.addTab(self.player, "Animation")
        self.sub_tabs = tabs
        top = QWidget()
        tl = QVBoxLayout(top)
        tl.addLayout(bar)
        tl.addWidget(tabs, 1)
        bot = QWidget()
        bl = QVBoxLayout(bot)
        bl.addWidget(self.info_label)
        bl.addWidget(self.qoi_table, 1)
        bl.addLayout(exp)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(top)
        split.addWidget(bot)
        split.setSizes([600, 250])
        QVBoxLayout(self).addWidget(split)

        self.run_box.activated.connect(lambda _i: self.show_run(self.run_box.currentText()))
        self.field_box.activated.connect(lambda _i: self.redraw_field())
        for w in (self.cmap_box, self.limits_box, self.zoom_box):
            w.currentIndexChanged.connect(lambda _i: self.redraw_field())
        for w in (self.iso_check, self.mesh_check, self.stream_check):
            w.toggled.connect(lambda _c: self.redraw_field())
        self.profile_btn.clicked.connect(self.plot_profile)
        self.png_btn.clicked.connect(self._export_figure)
        self.csv_btn.clicked.connect(self._export_csv)
        self.npz_btn.clicked.connect(self._export_npz)
        self.field_canvas.canvas.mpl_connect("button_press_event", self._on_click)
        project.subscribe(self._on_project)

    # -- data ----------------------------------------------------------------------------------
    @property
    def record(self) -> Any:
        return self.project.runs.get(self.run_id) if self.run_id else None

    def _on_project(self, topic: str) -> None:
        if topic == "run":
            self._refresh_runs()

    def _refresh_runs(self) -> None:
        self.run_box.blockSignals(True)
        self.run_box.clear()
        self.run_box.addItems(list(self.project.runs))
        if self.run_id in self.project.runs:
            self.run_box.setCurrentText(self.run_id)
        self.run_box.blockSignals(False)

    def _level_params(self, rec: Any) -> tuple[Any, dict]:
        gp = getattr(rec, "geometry_params", None)
        params = gp() if callable(gp) else (_get(rec, "params", default={}) or {})
        return _get(rec, "level", default=0), dict(params)

    def show_run(self, run_id: str) -> None:
        if run_id not in self.project.runs:
            return
        self.run_id = run_id
        self._tri = None
        self._refresh_runs()
        rec = self.record
        is_ok = bool(getattr(rec, "ok", True))
        status = "ok" if is_ok else str(getattr(rec, "status_name", _get(rec, "status")))
        digest = str(_get(rec, "config_hash", "hash", default=""))
        self.info_label.setText(f"Run {run_id}   status: {status}   config hash: {digest}")
        self.player.set_record(rec)
        names = list(call_flex(self.svc.results.field_names, rec) or [])
        cur = self.field_box.currentText()
        self.field_box.blockSignals(True)
        self.field_box.clear()
        self.field_box.addItems(names)
        if cur in names:
            self.field_box.setCurrentText(cur)
        elif "speed" in names:
            self.field_box.setCurrentText("speed")
        self.field_box.blockSignals(False)
        if status.lower() not in ("ok", "done"):
            for c in (self.field_canvas, self.forces_canvas):
                c.draw_with(
                    lambda fig, s=status: fig.text(0.5, 0.5, f"run status: {s}", ha="center")
                )
        else:
            self.redraw_field()
            self.redraw_forces()
        self.fill_qoi_table()

    # -- field map -----------------------------------------------------------------------------
    def redraw_field(self) -> None:
        rec = self.record
        name = self.field_box.currentText()
        if rec is None or not name:
            return
        try:
            fom = getattr(self.svc.results, "field_on_mesh", None)
            if fom is not None:
                rt, values = fom(rec, name)
            else:
                level, params = self._level_params(rec)
                rt = call_flex(self.svc.results.refined_triangulation, level, params)
                values = call_flex(self.svc.results.get_field, rec, name)
            self._tri = rt.triangulation() if hasattr(rt, "triangulation") else rt
            stream = None
            if self.stream_check.isChecked():
                stream = call_flex(self.svc.results.streamline_grid, rec, 120, 40)
            plot = self.svc.fields.plot_field
            kw = dict(
                cmap=self.cmap_box.currentText(),
                symmetric=self.limits_box.currentText() == "symmetric",
                isolines=self.iso_check.isChecked(),
                mesh_overlay=self.mesh_check.isChecked(),
                zoom=self.zoom_box.currentText(),
                streamlines=stream,
                title=name,
            )
            self.field_canvas.draw_with(lambda fig: call_flex(plot, fig, self._tri, values, **kw))
        except Exception:  # noqa: BLE001
            self._report(traceback.format_exc())

    def _report(self, tb: str) -> None:
        self.info_label.setText(f"Plot error: {tb.strip().splitlines()[-1]}")
        if self.bridge is not None:
            self.bridge.log_record.emit(
                {"level": "ERROR", "name": "ui.results", "msg": tb, "pid": 0}
            )

    # -- forces --------------------------------------------------------------------------------
    def redraw_forces(self) -> None:
        rec = self.record
        if rec is None:
            return
        hist = _get(rec, "histories", default=None) or {}
        scal = _get(rec, "scalars", default={}) or {}
        try:
            if hist and "t" in hist and len(hist["t"]) > 2:
                t = np.asarray(hist["t"])
                f = self.svc.forces

                def fn(fig: Any) -> None:
                    gs = fig.add_gridspec(1, 2, width_ratios=[2, 1])
                    sub = fig.add_subfigure(gs[0])
                    call_flex(
                        f.plot_histories,
                        sub,
                        t,
                        hist.get("C_D"),
                        hist.get("C_L"),
                        hist.get("dp"),
                        hist.get("window"),
                    )
                    sub2 = fig.add_subfigure(gs[1])
                    call_flex(f.plot_spectrum, sub2, t, hist.get("C_L"))

                self.forces_canvas.draw_with(fn)
            else:
                text = (
                    "\n".join(
                        f"{k} = {float(v):.6g}"
                        for k, v in scal.items()
                        if k in ("C_D", "C_L", "dp", "Delta_p", "L_a")
                    )
                    or "steady run: see QoI table"
                )
                self.forces_canvas.draw_with(
                    lambda fig: fig.text(0.05, 0.6, text, fontsize=14, va="center")
                )
        except Exception:  # noqa: BLE001
            self._report(traceback.format_exc())

    # -- QoI table -----------------------------------------------------------------------------
    def fill_qoi_table(self) -> None:
        rec = self.record
        rows = list(call_flex(self.svc.results.qoi_table, rec) or []) if rec is not None else []
        self.qoi_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            if isinstance(r, (tuple, list)):
                r = dict(zip(("name", "value", "reference", "passed"), r, strict=False))
            name = _get(r, "name", "qoi", default="")
            value = _get(r, "value", default="")
            lo, hi = _get(r, "ref_lo", "lo", default=None), _get(r, "ref_hi", "hi", default=None)
            ref = _get(r, "reference", "ref", default=None)
            if ref is None and lo is not None:
                ref = f"[{float(lo):.6g}, {float(hi):.6g}]"
            passed = _get(r, "passed", "ok", "pass_", default=None)
            if isinstance(ref, (tuple, list)):
                ref = f"[{float(ref[0]):.6g}, {float(ref[1]):.6g}]"
            cells = [
                str(name),
                f"{value:.6g}" if isinstance(value, (int, float)) else str(value),
                "" if ref is None else str(ref),
                "" if passed is None else ("pass" if passed else "FAIL"),
            ]
            for j, c in enumerate(cells):
                it = QTableWidgetItem(c)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled)
                if j == 3 and c:
                    it.setBackground(status_colour("pass" if passed else "fail"))
                    it.setForeground(Qt.GlobalColor.black)
                self.qoi_table.setItem(i, j, it)
        self.qoi_table.resizeColumnsToContents()

    # -- profile -------------------------------------------------------------------------------
    def _on_click(self, event: Any) -> None:
        if not self.click_check.isChecked() or event.xdata is None or event.inaxes is None:
            return
        self._profile_pts.append((float(event.xdata), float(event.ydata)))
        if len(self._profile_pts) >= 2:
            (x0, y0), (x1, y1) = self._profile_pts[-2:]
            for k, v in zip(("x0", "y0", "x1", "y1"), (x0, y0, x1, y1), strict=True):
                self.pt_spins[k].setValue(v)
            self._profile_pts = []
            self.plot_profile()

    def plot_profile(self) -> None:
        rec = self.record
        name = self.field_box.currentText()
        if rec is None or not name:
            return
        p0 = (self.pt_spins["x0"].value(), self.pt_spins["y0"].value())
        p1 = (self.pt_spins["x1"].value(), self.pt_spins["y1"].value())
        try:
            out = call_flex(self.svc.results.line_profile, rec, name, p0, p1, 200)
            s, v = (out["s"], out["values"]) if isinstance(out, Mapping) else out[:2]
            s, v = np.asarray(s), np.asarray(v)

            plot = self.svc.fields.plot_line_profile
            self.profile_canvas.draw_with(
                lambda fig: call_flex(plot, fig, s, v, ylabel=name, label=name)
            )
        except Exception:  # noqa: BLE001
            self._report(traceback.format_exc())

    # -- exports -------------------------------------------------------------------------------
    def _current_canvas(self) -> MplCanvas:
        return (self.field_canvas, self.forces_canvas, self.profile_canvas)[
            self.sub_tabs.currentIndex()
        ]

    def export_figure(self, path: str) -> None:
        self._current_canvas().save(path)

    def export_csv(self, path: str) -> None:
        rec = self.record
        if rec is None:
            return
        scal = _get(rec, "scalars", default={}) or {}
        hist = _get(rec, "histories", default=None) or {}
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["# scalars"])
            w.writerow(["name", "value"])
            for k, v in scal.items():
                w.writerow([k, v])
            cols = [k for k, v in hist.items() if np.ndim(v) == 1]
            if cols:
                n = max(len(hist[c]) for c in cols)
                w.writerow([])
                w.writerow(["# histories"])
                w.writerow(cols)
                for i in range(n):
                    w.writerow([hist[c][i] if i < len(hist[c]) else "" for c in cols])

    def export_npz(self, path: str) -> None:
        rec = self.record
        if rec is None:
            return
        out = {}
        for n in call_flex(self.svc.results.field_names, rec):
            out[n] = np.asarray(call_flex(self.svc.results.get_field, rec, n))
        np.savez(path, **out)

    def _export_figure(self) -> None:
        p, _ = QFileDialog.getSaveFileName(
            self, "Save figure", "figure.png", "Images (*.png *.svg)"
        )
        if p:
            self.export_figure(p)

    def _export_csv(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Export CSV", "run.csv", "CSV (*.csv)")
        if p:
            self.export_csv(p)

    def _export_npz(self) -> None:
        p, _ = QFileDialog.getSaveFileName(self, "Export fields", "fields.npz", "NumPy (*.npz)")
        if p:
            self.export_npz(p)
