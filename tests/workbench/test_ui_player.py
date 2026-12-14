"""Snapshot player widget and the Case-tab 'Record snapshots' option (offscreen Qt)."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytestmark = pytest.mark.gui

from uqfe_workbench.services.project import Project  # noqa: E402
from uqfe_workbench.ui.widgets.player import SnapshotPlayer  # noqa: E402


def test_player_builds_steps_and_loops(qtbot, snap_record):
    pl = SnapshotPlayer()
    qtbot.addWidget(pl)
    pl.show()
    assert not pl.play_btn.isEnabled() or pl.record is None
    pl.set_record(snap_record)
    qtbot.waitUntil(lambda: pl.n_frames > 0, timeout=20_000)
    n = pl.n_frames
    assert pl.slider.maximum() == n - 1 and pl.index == 0 and pl.time_label.text().startswith("t =")
    art = pl.artist.coll
    pl.step()
    assert pl.index == 1 and pl.slider.value() == 1
    pl.slider.setValue(n - 1)
    assert pl.index == n - 1
    pl.step()  # loop wraps
    assert pl.index == 0
    pl.loop.setChecked(False)
    pl.set_frame(n - 1)
    pl.step()
    assert pl.index == n - 1 and not pl.playing
    pl.loop.setChecked(True)
    pl.fps.setValue(30)
    pl.play()
    assert pl.playing and pl.play_btn.text() == "Pause"
    qtbot.waitUntil(lambda: pl.index != n - 1, timeout=3000)
    pl.toggle()
    assert not pl.playing and pl.artist.coll is art  # still the one artist
    assert pl.last_update_ms < 50
    pl.field_box.setCurrentText("vorticity")
    pl.load_field()
    qtbot.waitUntil(lambda: pl.frames is not None and pl.frames.vmin < 0, timeout=20_000)
    assert pl.artist.label == "vorticity"


def test_player_export_and_no_snapshots(qtbot, snap_record, steady_record, tmp_path):
    pl = SnapshotPlayer()
    qtbot.addWidget(pl)
    pl.set_record(steady_record)
    assert not pl.play_btn.isEnabled() and "No snapshots" in pl.status.text()
    pl.set_record(snap_record)
    qtbot.waitUntil(lambda: pl.n_frames > 0, timeout=20_000)
    out = pl.export(str(tmp_path / "p.gif"))
    assert open(out, "rb").read(3) == b"GIF"


def test_case_option_to_results_animation_end_to_end(qtbot, borrowed_pool):
    from uqfe_workbench.ui.app import MainWindow

    w = MainWindow(Project(), pool=borrowed_pool, load_registry=False)
    qtbot.addWidget(w)
    w.show()
    tab = w.case_tab
    tab.mode_box.setCurrentText("steady")
    tab.snap_check.setChecked(True)
    assert "snapshots" not in tab.case_dict()["extra"] and tab.snap_row.isHidden()
    tab.mode_box.setCurrentText("unsteady")
    assert not tab.snap_row.isHidden()
    assert tab.snap_mode.currentText() == "period" and tab.snap_n.value() == 48
    tab.snap_mode.setCurrentText("uniform")
    tab.snap_n.setValue(5)
    tab.form.set_values({"U_max": 1.5, "nu": 1e-3, "dt": 0.02, "t_end": 0.2})
    assert tab.case_dict()["extra"]["snapshots"] == {"mode": "uniform", "n": 5, "dtype": "float32"}
    tab.start_run()
    qtbot.waitUntil(lambda: w.tabs.currentWidget() is w.results_tab, timeout=60_000)
    pl = w.results_tab.player
    qtbot.waitUntil(lambda: pl.n_frames > 0, timeout=20_000)
    assert 2 <= pl.n_frames <= 5
    tab.snap_check.setChecked(False)
    assert "snapshots" not in tab.case_dict()["extra"]
