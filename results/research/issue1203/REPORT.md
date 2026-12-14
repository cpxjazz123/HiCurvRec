# Issue #1203 report

## Fixed

- Added `test_build_main_writes_groups_and_hashes`: calls `build_issue1196.main()`
  against a temporary root, writes three graph/target pairs plus
  `groups_stats.json`, and verifies recorded graph/target SHA-256 values.
- Renamed the overlap counter to `evaluation_edges_excluded_from_eval`; the
  builder now records its actual semantics (evaluation keys removed from the
  evaluation set).
- Added a verifier regression test that rejects a no-host skipped-count mismatch
  against `STATUS.json`.
- Marked #1199 as historical/superseded by #1202.
- Refreshed `receipts_verify.txt` for #1196/#1197/#1198/#1199/#1200/#1201/#1202.

## Verification

- candidate full: **53 passed in 8.04s**
- reference: **6 passed in 1.59s**
- no-host candidate: **49 passed, 4 skipped in 7.64s**
- three groups: 68,920 / 68,927 / 68,927; `k=7`
- `model/*.py`: 4/4 byte-identical; codebooks 256/256/256.
- No Stage2/SID/Stage3/Stage4/R2/training/Stage3 evaluation/replay.
