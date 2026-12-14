[Re-spec v4, delivered by SendMessage mid-run; user-approved acceleration]
(1) Stop the level-0 data stage at 160 runs (indices 0-159): train on the first 128, test on the next 32. If the stage is unordered, test on whatever completed runs have index >= 128 and report the count.
(2) Trim the analysis: one per-node Sobol map, a single fit per learning-curve size, and the phase-hazard demonstration from stored data only (no extra runs). Document both cuts in STUDY_UNSTEADY.md.
