"""Snapshot player: animates field frames of an unsteady run on ONE Gouraud tripcolor artist.

Frames are computed in a background thread (``services.results.snapshot_frames``); playing only
swaps the node values (``set_array``) and repaints, with fixed colour limits and no contouring.
"""

from __future__ import annotations

import time
from typing import Any

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from uqfe_workbench.services import results as res
from uqfe_workbench.services.plotting import fields as pf
from uqfe_workbench.ui.jobs import run_in_thread
from uqfe_workbench.ui.widgets.mpl_canvas import MplCanvas

CMAP = {"vorticity": "RdBu_r", "u_y": "RdBu_r"}


class SnapshotPlayer(QWidget):
    frame_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.record: Any = None
        self.frames: Any = None
        self.artist: Any = None
        self.index = 0
        self.last_update_ms = 0.0
        self._token = 0
        self.canvas = MplCanvas(figsize=(7, 3.2))
        self.field_box = QComboBox()
        self.field_box.addItems(res.SNAPSHOT_FIELDS)
        self.play_btn = QPushButton("Play")
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 0)
        self.fps = QSpinBox()
        self.fps.setRange(5, 30)
        self.fps.setValue(15)
        self.fps.setSuffix(" fps")
        self.loop = QCheckBox("Loop")
        self.loop.setChecked(True)
        self.time_label = QLabel("t = -")
        self.gif_btn = QPushButton("Export GIF/MP4...")
        self.status = QLabel("No snapshots: tick 'Record snapshots' in the Case tab (unsteady).")
        self.status.setWordWrap(True)
        bar = QHBoxLayout()
        for w in (
            QLabel("Field"), self.field_box, self.play_btn, self.slider, self.fps, self.loop,
            self.time_label, self.gif_btn,
        ):  # fmt: skip
            bar.addWidget(w, 1 if w is self.slider else 0)
        lay = QVBoxLayout(self)
        lay.addLayout(bar)
        lay.addWidget(self.status)
        lay.addWidget(self.canvas, 1)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.play_btn.clicked.connect(self.toggle)
        self.slider.valueChanged.connect(self.set_frame)
        self.fps.valueChanged.connect(lambda v: self.timer.setInterval(int(1000 / v)))
        self.field_box.activated.connect(lambda _i: self.load_field())
        self.gif_btn.clicked.connect(self._export)

    # -- data ----------------------------------------------------------------------------------
    def set_record(self, rec: Any) -> None:
        self.pause()
        self.record, self.frames, self.artist = rec, None, None
        ok = rec is not None and res.has_snapshots(rec)
        for w in (self.play_btn, self.slider, self.gif_btn, self.field_box):
            w.setEnabled(ok)
        if not ok:
            self.canvas.clear()
            self.status.setText("No snapshots: tick 'Record snapshots' in the Case tab (unsteady).")
            self.slider.setRange(0, 0)
            return
        self.load_field()

    def load_field(self) -> None:
        if self.record is None or not res.has_snapshots(self.record):
            return
        self._token += 1
        token, name, rec = self._token, self.field_box.currentText(), self.record
        self.status.setText(f"computing {len(rec.snapshots['t'])} frames of {name} ...")
        run_in_thread(
            res.snapshot_frames,
            rec,
            name,
            on_result=lambda fr, t=token, n=name: self._frames_ready(t, n, fr),
            on_error=lambda tb: self.status.setText(
                "frames failed: " + tb.strip().splitlines()[-1]
            ),
        )

    def _frames_ready(self, token: int, name: str, fr: Any) -> None:
        if token != self._token or self.record is None:
            return  # a newer request superseded this one
        self.frames = fr
        rt = res.refined_triangulation(self.record.level, self.record.geometry_params())
        self.artist = pf.FrameArtist(
            rt, fr.frames, fr.t, (fr.vmin, fr.vmax), CMAP.get(name, "viridis"),
            res.obstacle_outline(self.record), name,
        )  # fmt: skip
        self.canvas.draw_with(self.artist.draw)
        self.artist.freeze_layout(self.canvas.figure)  # ... then only swap the node values
        n = len(fr.t)
        self.slider.blockSignals(True)
        self.slider.setRange(0, n - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        mode = self.record.snapshots.get("mode", "")
        self.status.setText(f"{n} frames ({mode}); colour limits fixed over all frames")
        self.set_frame(0)

    # -- playback ------------------------------------------------------------------------------
    @property
    def n_frames(self) -> int:
        return 0 if self.frames is None else len(self.frames.t)

    def set_frame(self, i: int) -> None:
        if self.artist is None:
            return
        i = int(min(max(i, 0), self.n_frames - 1))
        t0 = time.perf_counter()
        self.artist.update(i)
        self.canvas.canvas.draw_idle()
        self.last_update_ms = 1e3 * (time.perf_counter() - t0)
        self.index = i
        if self.slider.value() != i:
            self.slider.blockSignals(True)
            self.slider.setValue(i)
            self.slider.blockSignals(False)
        self.time_label.setText(f"t = {self.frames.t[i]:.4f}")
        self.frame_changed.emit(i)

    def step(self) -> None:
        """Advance one frame (wraps if looping, else stops at the end)."""
        nxt = self.index + 1
        if nxt >= self.n_frames:
            if not self.loop.isChecked():
                self.pause()
                return
            nxt = 0
        self.set_frame(nxt)

    def _tick(self) -> None:
        self.step()

    @property
    def playing(self) -> bool:
        return self.timer.isActive()

    def play(self) -> None:
        if self.n_frames < 2:
            return
        self.timer.start(int(1000 / self.fps.value()))
        self.play_btn.setText("Pause")

    def pause(self) -> None:
        self.timer.stop()
        self.play_btn.setText("Play")

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    # -- export --------------------------------------------------------------------------------
    def export(self, path: str) -> str:
        if self.artist is None:
            raise ValueError("no frames to export")
        return pf.export_animation(path, self.artist, self.fps.value())

    def _export(self) -> None:
        flt = "GIF (*.gif)" + (";;MP4 (*.mp4)" if pf.ffmpeg_available() else "")
        path, _ = QFileDialog.getSaveFileName(self, "Export animation", "snapshots.gif", flt)
        if not path:
            return
        self.status.setText(f"writing {path} ...")
        run_in_thread(
            self.export,
            path,
            on_result=lambda p: self.status.setText(f"saved {p}"),
            on_error=lambda tb: self.status.setText(
                "export failed: " + tb.strip().splitlines()[-1]
            ),
        )
