# Issue #1199 run log

- Read #1196/#1197 implementation and confirm the old shared-row defect.
- Rebuilt #1196 groups from a construction-only graph; support/evaluation
  row slices disjoint; graph-present evaluation edges removed.
- Re-ran candidate tests (48 passed in 7.22s) and no-host candidate tests
  (45 passed, 3 skipped in 7.42s).
- Regenerated #1197 tests (45 passed in 8.93s) and no-host
  (44 passed, 1 skipped in 9.17s).
- No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay.
