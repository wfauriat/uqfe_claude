"""Parameter form generated from a declarative parameter table (``services.case``).

Each table entry (dict or object) has: name, label, unit, default, min, max, step, tooltip.
No numerics here: derived quantities, validation messages and the regime hint are supplied by the
caller (computed in services) through :meth:`set_derived`, :meth:`set_messages`, :meth:`set_regime`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QSlider,
    QVBoxLayout,
    QWidget,
)

_SLIDER_STEPS = 1000
REGIME_COLOURS = {"steady": "#2e7d32", "near onset": "#ef6c00", "shedding": "#c62828"}


def entry_get(entry: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from a dict-like or attribute-style table entry."""
    if isinstance(entry, Mapping):
        return entry.get(key, default)
    return getattr(entry, key, default)


def _decimals(step: float) -> int:
    s = f"{abs(step):.10f}".rstrip("0")
    return max(2, min(8, len(s.split(".")[1]) if "." in s else 2))


class ParamForm(QWidget):
    """Spin boxes + sliders with units and tooltips; emits :attr:`changed` on any edit."""

    changed = Signal()

    def __init__(self, table: Iterable[Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.table = list(table)
        self._spins: dict[str, QDoubleSpinBox] = {}
        self._sliders: dict[str, QSlider] = {}
        self._rows: dict[str, tuple[QWidget, QLabel]] = {}
        self._lock = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        form = QFormLayout()
        outer.addLayout(form)
        for e in self.table:
            name = entry_get(e, "name")
            lo, hi = float(entry_get(e, "min", 0.0)), float(entry_get(e, "max", 1.0))
            step = float(entry_get(e, "step", (hi - lo) / 100 or 0.01))
            spin = QDoubleSpinBox()
            spin.setDecimals(_decimals(step))
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setValue(float(entry_get(e, "default", lo)))
            unit = entry_get(e, "unit", "") or ""
            if unit:
                spin.setSuffix(f" {unit}")
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, _SLIDER_STEPS)
            tip = entry_get(e, "tooltip", "") or ""
            for w in (spin, slider):
                w.setToolTip(tip)
            spin.setObjectName(f"spin_{name}")
            slider.setObjectName(f"slider_{name}")
            row = QWidget()
            hl = QHBoxLayout(row)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.addWidget(spin, 1)
            hl.addWidget(slider, 1)
            msg = QLabel("")
            msg.setStyleSheet("color: #c62828;")
            msg.setWordWrap(True)
            msg.hide()
            box = QWidget()
            vl = QVBoxLayout(box)
            vl.setContentsMargins(0, 0, 0, 0)
            vl.setSpacing(0)
            vl.addWidget(row)
            vl.addWidget(msg)
            lab = QLabel(str(entry_get(e, "label", name)))
            lab.setToolTip(tip)
            form.addRow(lab, box)
            self._spins[name], self._sliders[name], self._rows[name] = spin, slider, (box, msg)
            spin.valueChanged.connect(lambda _v, n=name: self._from_spin(n))
            slider.valueChanged.connect(lambda _v, n=name: self._from_slider(n))
            self._sync_slider(name)
        self.derived_label = QLabel("")
        self.derived_label.setObjectName("derived_label")
        self.regime_badge = QLabel("")
        self.regime_badge.setObjectName("regime_badge")
        self.messages_label = QLabel("")
        self.messages_label.setObjectName("messages_label")
        self.messages_label.setStyleSheet("color: #c62828;")
        self.messages_label.setWordWrap(True)
        outer.addWidget(self.derived_label)
        outer.addWidget(self.regime_badge)
        outer.addWidget(self.messages_label)

    # -- values --------------------------------------------------------------------------------
    def names(self) -> list[str]:
        return list(self._spins)

    def values(self) -> dict[str, float]:
        return {n: float(s.value()) for n, s in self._spins.items()}

    def set_values(self, values: Mapping[str, float]) -> None:
        self._lock = True
        try:
            for n, v in values.items():
                if n in self._spins:
                    self._spins[n].setValue(float(v))
                    self._sync_slider(n)
        finally:
            self._lock = False
        self.changed.emit()

    def set_enabled_params(self, names: Iterable[str]) -> None:
        """Show only the listed parameters (e.g. hide dt / t_end for steady mode)."""
        keep = set(names)
        for n, (box, _msg) in self._rows.items():
            lab = self.layout().itemAt(0).layout().labelForField(box)
            box.setVisible(n in keep)
            if lab is not None:
                lab.setVisible(n in keep)

    # -- feedback ------------------------------------------------------------------------------
    def set_derived(self, derived: Mapping[str, float] | None) -> None:
        if not derived:
            self.derived_label.setText("")
            return
        self.derived_label.setText(
            "Derived: " + ",  ".join(f"{k} = {float(v):.4g}" for k, v in derived.items())
        )

    def set_regime(self, regime: Any) -> None:
        if isinstance(regime, Mapping):
            text = str(regime.get("label") or regime.get("regime") or "")
            if text == "unknown":
                text = ""
        else:
            text = str(regime or "")
        if not text or text == "None":
            self.regime_badge.setText("")
            self.regime_badge.setStyleSheet("")
            return
        colour = next((c for k, c in REGIME_COLOURS.items() if k in text.lower()), "#555555")
        detail = (
            f" (Re_c ~ {regime['Re_c']:.0f})"
            if isinstance(regime, Mapping) and regime.get("Re_c")
            else ""
        )
        self.regime_badge.setText(f"Regime: {text}{detail}")
        self.regime_badge.setStyleSheet(
            f"background:{colour}; color:white; border-radius:4px; padding:2px 6px;"
        )

    def set_messages(self, messages: Iterable[str]) -> None:
        msgs = list(messages)
        self.messages_label.setText("\n".join(f"⚠ {m}" for m in msgs))
        # Inline per-parameter messages when a message names the parameter.
        for n, (_box, lab) in self._rows.items():
            mine = [m for m in msgs if n in str(m).split()[0:1] or f"{n}:" in str(m)]
            lab.setText("; ".join(mine))
            lab.setVisible(bool(mine))

    # -- internals -----------------------------------------------------------------------------
    def _sync_slider(self, n: str) -> None:
        s, sl = self._spins[n], self._sliders[n]
        span = s.maximum() - s.minimum()
        pos = 0 if span <= 0 else round((s.value() - s.minimum()) / span * _SLIDER_STEPS)
        sl.blockSignals(True)
        sl.setValue(pos)
        sl.blockSignals(False)

    def _from_spin(self, n: str) -> None:
        self._sync_slider(n)
        if not self._lock:
            self.changed.emit()

    def _from_slider(self, n: str) -> None:
        s, sl = self._spins[n], self._sliders[n]
        s.setValue(s.minimum() + (s.maximum() - s.minimum()) * sl.value() / _SLIDER_STEPS)
