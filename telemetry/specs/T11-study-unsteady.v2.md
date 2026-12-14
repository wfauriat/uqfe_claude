[Re-spec v2, delivered by SendMessage mid-run; user-approved compute dial-down]
1. Test set: no separate test set. Train on the first 128 points of the 192-point Sobol sequence and test on the last 64. If a test-set stage was already queued, launch no new test runs; use any completed separate test runs as extra test points.
2. Morris on the best surrogate (large r), plus a small solver spot-check (e.g. r=2 trajectories, or reuse runs).
3. Level-1 calibration truths: only the 12 already queued; no extra level-1 batches. Report coverage with its binomial uncertainty.
Document these choices and their rationale in STUDY_UNSTEADY.md.
