# Build log

Coordinator: Claude Opus 5.5; workers: Claude Sonnet 5.5 sub-agents (effort medium).
Task IDs match `telemetry/ledger.jsonl` and `telemetry/specs/`.

## G0 — scaffold (coordinator)
* uv environment (Python 3.13), `pyproject.toml`, ruff + pytest config (`-m 'not slow'` default).
* Frozen contracts: `ufe.mesh.Mesh`, `uqkit.model` (Model/ModelResult/Status), layout in DESIGN.md.
* Independence test: `tests/test_independence.py`.
