"""Embedded matplotlib canvas: INTERFACE STUB (frozen API, WP5).

``MplCanvas(QWidget)``: FigureCanvasQTAgg + NavigationToolbar2QT; ``.figure``; ``draw_with(fn)``
where ``fn(fig)`` is a pure plotting function from ``uqfe_workbench.services.plotting`` that draws
into the given Figure; ``clear()``; ``save(path)``.
"""

from __future__ import annotations
