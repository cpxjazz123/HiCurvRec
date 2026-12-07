# Issue #863 RUN_LOG — complete refutation appendix (no training)

- INFRA_MODE FROZEN; no training; no candidate/model/tools/Stage3/assets edits; no changes to the
  frozen issue855/857/858/859/860 files.
- `build_refutations.py`: reads the six HYPOTHESES.json files, the issue861 calibration audit and the
  frozen calibration audit fields; writes the merged .tex and COMPLETE_AUDIT_SUMMARY.json
  (29 hypotheses, 99 deliverables).
- `test_complete_refutations.py`: parses the tex tables and compares every row to the source JSONs;
  validates all deliverable hashes and the LaTeX structure.

## Results

- BUILD.log: EXIT=0 (29 refutations, 99 deliverables).
- PYTEST.log: 4 passed.
