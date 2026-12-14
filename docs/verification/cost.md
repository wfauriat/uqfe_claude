# Cost scaling of the ufe_uq adapter

Machine: 20 logical CPUs; 1 BLAS/OMP thread per process. Design: Sobol over Re, yc, radius, aspect, angle (validity box).

## Level 0, steady

Median wall time per run (serial, 10 samples, 10 OK): **2.49 s**.

Throughput (28 samples per worker count):

| workers | runs/s | speed-up | efficiency |
|---|---|---|---|
| 1 | 0.656 | 1.00 | 1.00 |
| 2 | 1.296 | 1.98 | 0.99 |
| 4 | 2.199 | 3.35 | 0.84 |
| 8 | 3.013 | 4.59 | 0.57 |
| 12 | 2.826 | 4.31 | 0.36 |
| 14 | 2.656 | 4.05 | 0.29 |

## Level 1, steady

Median wall time per run (serial, 4 samples, 4 OK): **6.56 s**.

Throughput (14 samples per worker count):

| workers | runs/s | speed-up | efficiency |
|---|---|---|---|
| 1 | 0.138 | 1.00 | 1.00 |
| 2 | 0.219 | 1.58 | 0.79 |
| 4 | 0.389 | 2.82 | 0.70 |
| 8 | 0.434 | 3.14 | 0.39 |
| 12 | 0.412 | 2.98 | 0.25 |
| 14 | 0.380 | 2.75 | 0.20 |

## Level 0, unsteady (DFG 2D-2)

One run: **26 s**, status OK; scalars {'C_D_max': 3.2509, 'C_D_mean': 3.2156, 'C_D_amp': 0.0352, 'C_L_max': 1.025, 'C_L_amp': 1.0429, 'C_L_rms': 0.7364, 'St': 0.3044, 'dp_half': 2.5007, 'dp_mean': 2.4757, 't_periodic': 4.029, 'shedding': 1.0, 'Re': 100.0}.

## One-day study (24 h wall time, best measured throughput)

| level | runs/s | runs per day |
|---|---|---|
| 0 | 3.013 | 260,318 |
| 1 | 0.434 | 37,487 |
