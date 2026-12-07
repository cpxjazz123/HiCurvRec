# Issue #863 REPORT — complete refutation appendix

## 1. Inputs

HYPOTHESES.json of issues 830/834/839/849/853/861, the issue861 CALIBRATION_AUDIT.json and the
frozen calibration audit fields (Spearman, log distortion), all read-only.

## 2. Outputs

- LATEX_COMPLETE_REFUTATIONS.tex: a merged booktabs refutation table (29 rows, stage-tagged) and a
  calibration fidelity table.
- COMPLETE_AUDIT_SUMMARY.json: stage map, refutation records, calibration records and 99 deliverable
  hashes for issues 855/857/858/859/860/861.
- test_complete_refutations.py: tex-vs-JSON consistency, hash/path validation, LaTeX syntax checks.

## 3. Verification

BUILD.log EXIT=0; PYTEST.log 4 passed (refutation rows, calibration rows, deliverable hashes, LaTeX
structure).

## 4. Verdict

The three-stage (upstream/midstream/downstream) refutation loop is complete and machine-verified;
the appendix is ready for the paper.
