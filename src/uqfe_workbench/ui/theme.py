"""Light / dark palettes for the workbench (Fusion style; no external theme dependency)."""

from __future__ import annotations

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

THEMES = ("system", "light", "dark")

# Status colours shared by the run table, ops log and QoI table (background, light-friendly).
STATUS_COLOURS = {
    "ok": "#c8e6c9",
    "done": "#c8e6c9",
    "running": "#bbdefb",
    "queued": "#eeeeee",
    "failed": "#ffcdd2",
    "cancelled": "#ffe0b2",
    "pass": "#c8e6c9",
    "fail": "#ffcdd2",
}


def status_colour(status: str) -> QColor:
    """Background colour for a run / job status (failures are data: always visibly marked)."""
    s = str(status).lower()
    if s in STATUS_COLOURS:
        return QColor(STATUS_COLOURS[s])
    if s.startswith("fail") or "error" in s or "diverg" in s or "nan" in s:
        return QColor(STATUS_COLOURS["failed"])
    return QColor("#fff9c4")


def _dark_palette() -> QPalette:
    p = QPalette()
    base, text = QColor(37, 37, 38), QColor(220, 220, 220)
    p.setColor(QPalette.ColorRole.Window, QColor(45, 45, 48))
    p.setColor(QPalette.ColorRole.WindowText, text)
    p.setColor(QPalette.ColorRole.Base, base)
    p.setColor(QPalette.ColorRole.AlternateBase, QColor(50, 50, 52))
    p.setColor(QPalette.ColorRole.ToolTipBase, QColor(60, 60, 60))
    p.setColor(QPalette.ColorRole.ToolTipText, text)
    p.setColor(QPalette.ColorRole.Text, text)
    p.setColor(QPalette.ColorRole.Button, QColor(55, 55, 58))
    p.setColor(QPalette.ColorRole.ButtonText, text)
    p.setColor(QPalette.ColorRole.BrightText, QColor(255, 80, 80))
    p.setColor(QPalette.ColorRole.Highlight, QColor(42, 130, 218))
    p.setColor(QPalette.ColorRole.HighlightedText, QColor(255, 255, 255))
    return p


def apply_theme(app: QApplication, name: str = "system") -> None:
    """Apply ``name`` in {"system", "light", "dark"} to the application."""
    if name == "system":
        app.setStyle(app.property("_uqfe_default_style") or app.style().objectName())
        app.setPalette(app.style().standardPalette())
        return
    if app.property("_uqfe_default_style") is None:
        app.setProperty("_uqfe_default_style", app.style().objectName())
    app.setStyle("Fusion")
    app.setPalette(_dark_palette() if name == "dark" else app.style().standardPalette())
