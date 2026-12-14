## CPU time (machine-side compute)

Machine: 20 logical CPUs (10 physical cores), 16 GB RAM. Build window (ledger): 4.16 h, i.e. 83 logical-CPU-hours available (42 physical-core-hours).

| estimate | CPU-hours | what it is |
|---|---|---|
| A. machine busy since boot | 48.1 | all processes since boot (4.71 h ago, ~33 min before the build), incl. desktop/IDE |
| A′. A minus idle baseline | 46.0 | baseline 0.44 busy cores measured now × time since boot; upper bound for the build |
| B. Claude Code process + reaped children (pid 27190) | 4.5 | 0.30 h the CLI itself + 4.2 h foreground commands/tests/scripts; lower bound (nohup'd background jobs not counted) |
| C. solver runs (itemised, wall × 1 thread) | 26.4 | core-occupancy of recorded solver runs (below) |

Itemised solver runs (C):

| group | runs | core-hours |
|---|---|---|
| DFG 2D-2 verification runs | 6 | 1.77 |
| onset map_level0 | 83 | 2.02 |
| onset map_level1 | 8 | 1.00 |
| onset validate | 4 | 1.23 |
| study runs: pilot/runs | 16 | 0.01 |
| study runs: quickstart_study/runs | 4 | 0.01 |
| study runs: study_steady/L0 | 1991 | 1.61 |
| study runs: study_steady/L1 | 56 | 0.24 |
| study runs: study_steady/L2 | 17 | 0.49 |
| study runs: study_steady/U0 | 2 | 0.03 |
| study runs: study_unsteady/L0 | 160 | 13.32 |
| study runs: study_unsteady/L1 | 10 | 3.64 |
| study runs: study_unsteady/conv_prod | 6 | 0.26 |
| study runs: study_unsteady/conv_tight | 6 | 0.64 |
| study runs: study_unsteady/dim | 4 | 0.13 |

Solver core-occupancy timeline from C (mean busy cores per 30 min, UTC):

| 17:00 | 17:30 | 18:00 | 18:30 | 19:00 | 19:30 | 20:00 | 20:30 | 21:00 |
|---|---|---|---|---|---|---|---|---|
| 0.0 | 1.3 | 3.5 | 2.2 | 2.0 | 8.6 | 12.0 | 10.7 | 0.4 |

Reading: estimate A′ gives about 46 logical-CPU-hours over the 4.2 h build window, i.e. on average 11.1 busy logical CPUs out of 20 (the machine has 10 physical cores). The load was very uneven: G0–G2 were mostly agent reasoning and short tests, while the G3/G4 campaigns kept 9–12 solver processes busy for about 1.5 h (timeline), on top of surrogate fitting, samplers and tests in parent processes. The recorded solver runs (C, 26 core-hours) are dominated by the periodic-regime study (level-0 training set plus level-1 truths). In that phase CPU and RAM were the binding constraints, not LLM throughput: load reached ~31 on 20 logical CPUs, memory fell to 1.5 GB, and the user-approved cuts (level-1 verification pairs, test-set size, onset level-1 checks) traded CPU-hours for wall-clock time. C is wall-based, so in oversubscribed periods it overstates the CPU each run actually received, and it omits work outside recorded runs (fits, MCMC, tests, the steady study's early discarded passes, T10's stopped map pool).
