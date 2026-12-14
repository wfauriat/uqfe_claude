"""Package independence rule: uqkit never imports ufe; core ufe never imports uqkit."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1] / "src"


def _imports(pkg: str, forbidden: str) -> list[str]:
    pat = re.compile(rf"^\s*(from|import)\s+{forbidden}\b", re.M)
    return [str(p) for p in (ROOT / pkg).rglob("*.py") if pat.search(p.read_text())]


def test_uqkit_does_not_import_ufe():
    assert _imports("uqkit", "ufe") == []


def test_ufe_does_not_import_uqkit():
    assert _imports("ufe", "uqkit") == []
