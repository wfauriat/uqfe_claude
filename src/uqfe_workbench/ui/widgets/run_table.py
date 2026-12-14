"""Read-only table of runs with status colours (failures are data, never plotted as values)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QAbstractItemView, QTableWidget, QTableWidgetItem, QWidget

from uqfe_workbench.ui.theme import status_colour

DEFAULT_COLUMNS = ("id", "status", "hash", "wall_time")


class RunTable(QTableWidget):
    """Rows are mappings (or objects) with the columns' keys; the ``status`` column is coloured."""

    row_activated = Signal(str)  # id of the double-clicked row

    def __init__(self, columns: Iterable[str] = DEFAULT_COLUMNS, parent: QWidget | None = None):
        super().__init__(0, 0, parent)
        self.columns = list(columns)
        self.setColumnCount(len(self.columns))
        self.setHorizontalHeaderLabels(self.columns)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setAlternatingRowColors(True)
        self.horizontalHeader().setStretchLastSection(True)
        self.verticalHeader().setVisible(False)
        self._ids: list[str] = []
        self.cellDoubleClicked.connect(self._on_double)

    @staticmethod
    def _get(row: Any, key: str) -> Any:
        return row.get(key, "") if isinstance(row, Mapping) else getattr(row, key, "")

    def set_runs(self, rows: Iterable[Any]) -> None:
        rows = list(rows)
        self.setRowCount(len(rows))
        self._ids = []
        for i, row in enumerate(rows):
            self._ids.append(str(self._get(row, self.columns[0])))
            for j, col in enumerate(self.columns):
                v = self._get(row, col)
                text = f"{v:.4g}" if isinstance(v, float) else str(v)
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                if col == "status":
                    item.setBackground(status_colour(text))
                    item.setForeground(Qt.GlobalColor.black)
                self.setItem(i, j, item)
        self.resizeColumnsToContents()

    def _on_double(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._ids):
            self.row_activated.emit(self._ids[row])
