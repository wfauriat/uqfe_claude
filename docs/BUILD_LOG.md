# Build log

Coordinator: Claude Opus 5.5; workers: Claude Sonnet 5.5 sub-agents (effort medium).
Task IDs match `telemetry/ledger.jsonl` and `telemetry/specs/`.

## G0 — scaffold (coordinator)
* uv environment (Python 3.13), `pyproject.toml`, ruff + pytest config (`-m 'not slow'` default).
* Frozen contracts: `ufe.mesh.Mesh`, `uqkit.model` (Model/ModelResult/Status), layout in DESIGN.md.
* Independence test: `tests/test_independence.py`.

## Reference data check (T00)
FEATFLOW DFG pages (TU Dortmund, benchmarks 1 and 2) checked: Re = Ū D/ν with Ū = 2U_max/3 (mean
velocity), cylinder centre (0.2, 0.2), D = 0.1, do-nothing outflow ν∂ₙu − pn = 0, forces from
σ = ν∇u − pI. 2D-1 high-accuracy values (Nabh 1998): C_D = 5.57953523384, C_L = 0.010618948146,
Δp = 0.11752016697. The 1996 min/max intervals are not on those pages; they are taken from
Schäfer & Turek (1996), Notes Numer. Fluid Mech. 52, 547–566, Table 4 (as reproduced in SPEC §3), and are
consistent with the Nabh values and with the FEATFLOW Q2/P1disc 2D-2 results (St ≈ 0.3019,
C_L,max ≈ 0.986, C_D,max ≈ 3.22).
