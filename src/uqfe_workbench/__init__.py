"""uqfe_workbench: desktop workbench over ufe + uqkit (WP5, docs/plans/WP5-workbench-gui.md).

Layering (enforced by tests/test_independence.py):
  services/  pure Python, NO Qt; the only workbench code importing ufe / uqkit / ufe_uq.
  ui/        PySide6 widgets; imports services only.
"""
