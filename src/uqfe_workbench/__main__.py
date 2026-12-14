"""Entry point: ``uqfe-workbench`` or ``python -m uqfe_workbench``."""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import PySide6  # noqa: F401
    except ImportError:
        print(
            "The workbench needs the optional GUI dependencies: `uv sync --extra gui` "
            "(or `pip install uqfe[gui]`).",
            file=sys.stderr,
        )
        return 2
    from uqfe_workbench.ui.app import run_app

    return run_app(sys.argv)


if __name__ == "__main__":
    raise SystemExit(main())
