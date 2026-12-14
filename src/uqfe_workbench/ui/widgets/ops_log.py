"""Read-only operations log: jobs / workers table and log stream (replaces any console).

No command input, no code execution. The only inputs are a level filter, a search box (filters
the displayed log lines) and "Save log...".
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from uqfe_workbench.ui.theme import status_colour

COLUMNS = (
    "Job",
    "Kind",
    "Status",
    "Progress",
    "Elapsed / ETA",
    "PID",
    "Current hash",
    "CPU %",
    "RSS MB",
)
LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def _fmt_time(seconds: float | None) -> str:
    if seconds is None:
        return "?"
    s = int(max(0, seconds))
    return (
        f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
        if s >= 3600
        else f"{s // 60:d}:{s % 60:02d}"
    )


def _item(text: str) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setFlags(Qt.ItemFlag.ItemIsEnabled)  # not editable, not even selectable
    return it


class OpsLog(QWidget):
    def __init__(self, parent: QWidget | None = None, max_records: int = 5000) -> None:
        super().__init__(parent)
        self.records: deque[dict[str, Any]] = deque(maxlen=max_records)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(COLUMNS))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setStretchLastSection(True)

        self.view = QPlainTextEdit()
        self.view.setReadOnly(True)
        self.view.setMaximumBlockCount(5000)
        self.level_box = QComboBox()
        self.level_box.addItems(LEVELS)
        self.level_box.setCurrentText("INFO")
        self.search = QLineEdit()
        self.search.setPlaceholderText("search log...")
        self.search.setClearButtonEnabled(True)
        self.save_btn = QPushButton("Save log...")
        bar = QHBoxLayout()
        bar.addWidget(self.level_box)
        bar.addWidget(self.search, 1)
        bar.addWidget(self.save_btn)
        logw = QWidget()
        lv = QVBoxLayout(logw)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addLayout(bar)
        lv.addWidget(self.view, 1)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.table)
        split.addWidget(logw)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(split)

        self.level_box.currentTextChanged.connect(lambda _t: self._refresh_view())
        self.search.textChanged.connect(lambda _t: self._refresh_view())
        self.save_btn.clicked.connect(self._save_dialog)

    # -- jobs / workers ------------------------------------------------------------------------
    def update_jobs(self, jobs: Iterable[Any]) -> None:
        rows: list[tuple[Any, Any]] = []
        for j in jobs:
            rows.append((j, None))
            rows.extend((j, w) for w in (getattr(j, "workers", None) or []))
        self.table.setRowCount(len(rows))
        for i, (j, w) in enumerate(rows):
            if w is None:
                eta = _fmt_time(getattr(j, "eta", None))
                cells = [
                    f"{j.job_id}  {getattr(j, 'name', '')}".strip(),
                    str(j.kind),
                    str(j.status),
                    "",
                    f"{_fmt_time(j.elapsed)} / {eta}",
                    "",
                    "",
                    "",
                    "",
                ]
                for c, text in enumerate(cells):
                    self.table.setItem(i, c, _item(text))
                self.table.item(i, 2).setBackground(status_colour(str(j.status)))
                self.table.item(i, 2).setForeground(Qt.GlobalColor.black)
                bar = QProgressBar()
                bar.setRange(0, 1000)
                bar.setValue(int(1000 * min(1.0, max(0.0, float(j.progress)))))
                bar.setFormat(
                    f"%p%  ({j.n_done}/{j.n_total}, {j.n_failed} failed)" if j.n_total else "%p%"
                )
                bar.setTextVisible(True)
                self.table.setCellWidget(i, 3, bar)
            else:
                cells = [
                    "   worker",
                    "",
                    "",
                    "",
                    "",
                    str(w.pid),
                    str(w.current or ""),
                    f"{w.cpu_percent:.0f}",
                    f"{w.rss_mb:.0f}",
                ]
                self.table.removeCellWidget(i, 3)
                for c, text in enumerate(cells):
                    self.table.setItem(i, c, _item(text))
        self.table.resizeColumnsToContents()

    # -- log -----------------------------------------------------------------------------------
    def append_log(self, rec: Mapping[str, Any]) -> None:
        d = dict(rec)
        d.setdefault("time", time.time())
        self.records.append(d)
        if self._accepts(d):
            self.view.appendPlainText(self._format(d))

    @staticmethod
    def _level_no(rec: Mapping[str, Any]) -> int:
        lv = rec.get("level", "INFO")
        if isinstance(lv, int):
            return lv
        no = logging.getLevelName(str(lv).upper())
        return no if isinstance(no, int) else logging.INFO

    def _accepts(self, rec: Mapping[str, Any]) -> bool:
        if self._level_no(rec) < logging.getLevelName(self.level_box.currentText()):
            return False
        needle = self.search.text().strip().lower()
        return not needle or needle in self._format(rec).lower()

    @staticmethod
    def _format(rec: Mapping[str, Any]) -> str:
        ts = time.strftime("%H:%M:%S", time.localtime(rec.get("time", time.time())))
        lv = rec.get("level", "INFO")
        lv = logging.getLevelName(lv) if isinstance(lv, int) else lv
        pid = rec.get("pid")
        return (
            f"{ts} {lv:<7} {rec.get('name', '')}{f' [{pid}]' if pid else ''}: {rec.get('msg', '')}"
        )

    def _refresh_view(self) -> None:
        self.view.setPlainText("\n".join(self._format(r) for r in self.records if self._accepts(r)))

    def text(self) -> str:
        """Currently displayed (filtered) log text."""
        return self.view.toPlainText()

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self._format(r) for r in self.records) + "\n")

    def _save_dialog(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save log", "workbench.log", "Log (*.log *.txt)"
        )
        if path:
            self.save(path)
