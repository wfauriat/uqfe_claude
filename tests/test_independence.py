"""Package layering rules.

- uqkit never imports ufe; core ufe never imports uqkit (only the adapter ufe_uq imports both).
- ufe, uqkit, ufe_uq never import Qt or the workbench (installable without GUI dependencies).
- uqfe_workbench.services never imports Qt; uqfe_workbench.ui never imports ufe/uqkit/ufe_uq.
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1] / "src"
QT = r"(PySide6|PyQt5|PyQt6|qtpy|matplotlib\.backends\.backend_qt\w*)"


def _imports(sub: str, forbidden: str) -> list[str]:
    pat = re.compile(rf"^\s*(from|import)\s+{forbidden}\b", re.M)
    base = ROOT / sub
    if not base.exists():
        return []
    return [str(p) for p in base.rglob("*.py") if pat.search(p.read_text())]


def test_uqkit_does_not_import_ufe():
    assert _imports("uqkit", "ufe") == []


def test_ufe_does_not_import_uqkit():
    assert _imports("ufe", "uqkit") == []


def test_core_packages_do_not_import_gui():
    for pkg in ("ufe", "uqkit", "ufe_uq"):
        assert _imports(pkg, QT) == [], pkg
        assert _imports(pkg, "uqfe_workbench") == [], pkg


def test_services_do_not_import_qt():
    assert _imports("uqfe_workbench/services", QT) == []


def test_ui_does_not_import_core_packages():
    for pkg in ("ufe", "uqkit", "ufe_uq"):
        assert _imports("uqfe_workbench/ui", pkg) == [], pkg
