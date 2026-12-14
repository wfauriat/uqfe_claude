#!/usr/bin/env python3
"""Render screenshots of every workbench tab (offscreen) into docs/figures/workbench/*.png.

Populates each tab with tiny real data: a level-0 steady run (DFG 2D-1), a 4-run level-0 campaign,
a GP on a small synthetic dataset, Laplace + short MCMC on that GP, and an unsteady level-0 run with
recorded snapshots (relaxed periodicity tolerances so that it finishes in seconds; the physical
period is not the benchmark value). Usage::

    OMP_NUM_THREADS=1 QT_QPA_PLATFORM=offscreen uv run python scripts/workbench_screenshots.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from PySide6.QtCore import QCoreApplication, QEvent  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from uqfe_workbench.services import case as case_svc  # noqa: E402
from uqfe_workbench.services.project import Project  # noqa: E402
from uqfe_workbench.services.runners import RunnerPool  # noqa: E402
from uqfe_workbench.ui.app import MainWindow  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "figures" / "workbench"


def wait(app: QApplication, cond, timeout: float = 120.0) -> None:
    t0 = time.time()
    while not cond():
        app.processEvents()
        time.sleep(0.02)
        if time.time() - t0 > timeout:
            raise TimeoutError("screenshot script timed out")


def settle(app: QApplication, s: float = 0.4) -> None:
    t0 = time.time()
    while time.time() - t0 < s:
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        time.sleep(0.01)


def grab(app: QApplication, widget, name: str) -> None:
    settle(app)
    widget.grab().save(str(OUT / f"{name}.png"))
    print("wrote", OUT / f"{name}.png")


def tab_named(w: MainWindow, cls: str):
    return next(
        w.tabs.widget(i) for i in range(w.tabs.count()) if type(w.tabs.widget(i)).__name__ == cls
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="wb_shots_"))
    app = QApplication.instance() or QApplication(sys.argv)
    pool = RunnerPool(2)
    w = MainWindow(Project(), pool=pool)
    w.resize(1280, 820)
    w.show()
    settle(app)

    # Case + Results: DFG 2D-1 at level 0
    case = w.case_tab
    case.preset_box.setCurrentIndex(1)
    case._apply_preset(1)
    w.tabs.setCurrentWidget(case)
    settle(app, 1.0)
    grab(app, w, "case")
    case.start_run()
    wait(app, lambda: w.tabs.currentWidget() is w.results_tab)
    res = w.results_tab
    res.field_box.setCurrentText("vorticity")
    res.limits_box.setCurrentText("symmetric")
    res.cmap_box.setCurrentText("RdBu_r")
    res.zoom_box.setCurrentText("wake")
    res.redraw_field()
    res.plot_profile()
    grab(app, w, "results")
    res.sub_tabs.setCurrentIndex(1)
    grab(app, w, "results_qoi_forces")
    res.sub_tabs.setCurrentIndex(0)

    # animation: unsteady run with period snapshots (relaxed periodicity detection)
    extra = {"K": 1, "n_cyc": 2, "tol_T": 0.5, "tol_A": 0.9, "amp_min": 0.0, "perturb": 0.2,
             "snapshots": {"mode": "period", "n": 24, "dtype": "float32"}}  # fmt: skip
    params = {"U_max": 1.5, "nu": 1e-3, "dt": 0.01, "t_end": 12.0}
    rec = case_svc.run_case(params, 0, "unsteady", extra)
    w.project.runs["unsteady-snapshots"] = rec
    w.project.notify("run")
    w.tabs.setCurrentWidget(res)
    res.show_run("unsteady-snapshots")
    for i in range(res.sub_tabs.count()):
        if res.sub_tabs.tabText(i) == "Animation":
            res.sub_tabs.setCurrentIndex(i)
    pl = res.player
    pl.field_box.setCurrentText("vorticity")
    pl.load_field()
    wait(app, lambda: pl.n_frames > 0 and pl.artist.label == "vorticity")
    pl.set_frame(pl.n_frames // 3)
    grab(app, w, "results_animation")
    pl.export(str(tmp / "vorticity_loop.gif"))  # GIF export check

    # Campaign: 4 level-0 steady runs (Re varies only), then the dataset browser
    camp = tab_named(w, "CampaignTab")
    w.tabs.setCurrentWidget(camp)
    camp.n_spin.setValue(4)
    camp.level_spin.setValue(0)
    camp.dir_edit.setText(str(tmp / "study"))
    camp.generate()
    grab(app, w, "campaign_design")
    camp.start()
    wait(app, lambda: camp.dataset is not None)
    grab(app, w, "campaign_run")

    # Surrogates: GP on a small synthetic dataset
    from uqkit.data import Dataset

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (24, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.2 * X[:, 2] + 0.01 * rng.normal(size=24)
    Dataset(["a", "b", "c"], X, np.zeros(24, int), {"y": y}).save(tmp / "toy")
    w.project.datasets["toy"] = str(tmp / "toy.npz")
    sur = tab_named(w, "SurrogatesTab")
    w.tabs.setCurrentWidget(sur)
    sur.load_dataset("toy")
    wait(app, lambda: sur.ds is not None)
    sur.restart_spin.setValue(2)
    sur.fit()
    wait(app, lambda: sur.rec is not None)
    sur.sob_n.setValue(128)
    sur.run_sobol()
    wait(app, lambda: "evaluations" in sur.sens_label.text())
    sur.save_to_project()
    grab(app, w, "surrogates")

    # Calibration: Laplace, then a short Metropolis run on the stored GP
    from uqkit.space import Parameter, ParameterSpace, Uniform

    w.project.space = ParameterSpace([Parameter(n, Uniform(0, 1)) for n in "abc"]).to_dict()
    w.project.notify("space")
    cal = tab_named(w, "CalibrationTab")
    w.tabs.setCurrentWidget(cal)
    settle(app)
    truth = np.array([[0.6, 0.4, 0.5]])
    y0 = float(sur.rec.models["y"].predict(truth)[0])
    cal.add_obs_row("y", y0 + 0.01, 0.05)
    for i in range(cal.par_table.rowCount()):
        cal._chk(i).setChecked(cal.par_table.item(i, 0).text() in ("a", "b"))
    cal.run()
    wait(app, lambda: not cal._busy and cal.result is not None)
    cal.engine_box.setCurrentText("metropolis")
    cal.settings_edit.setPlainText("{'n_chains': 3, 'n_draws': 1500, 'n_burn': 500, 'seed': 1}")
    cal.result = None
    cal.run()
    wait(app, lambda: not cal._busy and cal.result is not None)
    grab(app, w, "calibration")

    w.close()
    pool.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
