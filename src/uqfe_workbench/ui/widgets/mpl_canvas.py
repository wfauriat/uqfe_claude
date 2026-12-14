"""Embedded matplotlib canvas (frozen API, WP5).

``MplCanvas(QWidget)``: FigureCanvasQTAgg + NavigationToolbar2QT; ``.figure``; ``draw_with(fn)``
where ``fn(fig)`` is a pure plotting function from ``uqfe_workbench.services.plotting`` that draws
into the given Figure; ``clear()``; ``save(path)``.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget


class MplCanvas(QWidget):
    def __init__(
        self, parent: QWidget | None = None, *, toolbar: bool = True, figsize=(6.0, 4.0)
    ) -> None:
        super().__init__(parent)
        self.figure = Figure(figsize=figsize, layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self) if toolbar else None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        if self.toolbar is not None:
            lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas, 1)

    def draw_with(self, fn: Callable[[Figure], Any]) -> Any:
        """Clear the figure, let ``fn(fig)`` draw into it, and repaint. Returns fn's result."""
        try:
            self.figure.clear()  # clears the toolbar history: fails once Qt deleted the widget
        except RuntimeError:
            return None
        try:
            out = fn(self.figure)
        finally:
            self.canvas.draw_idle()
        return out

    def clear(self) -> None:
        self.figure.clear()
        self.canvas.draw_idle()

    def save(self, path: str | Path, **kw: Any) -> Path:
        """Save the figure (format from the suffix: png, svg, pdf)."""
        p = Path(path)
        self.figure.savefig(p, **kw)
        return p
