[Re-spec v3, delivered by SendMessage mid-run; user decision]
1. The unsteady study is level 0 only: no more paired level-0/level-1 runs, no new level-1 batches.
2. Level-1/2 runs are kept ONLY as synthetic calibration truths: keep completed runs and in-flight runs that are close to completion (> ~70 % of expected simulated time); stop the level-1 stage once those finish and cancel the rest.
3. Calibration: the main truth goes to the calibration demo, the rest to the coverage study, with a binomial CI. The discretisation-bias term comes from any completed level-0/level-1 pairs, else from the level-0-vs-finest DFG 2D-2 deviations in docs/VERIFICATION.md; state which was used.
4. Finish the level-0 set, run the analysis, write STUDY_UNSTEADY.md and document the cut.
