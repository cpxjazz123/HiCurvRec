# Issue #1203 report: main end-to-end test, field semantics, receipt closure

## Fixed

- Added `test_build_main_writes_groups_and_hashes`: calls `build_issue1196.main()`
  on a temporary repository, then verifies three graph/target files and their
  SHA-256 values in `groups_stats.json`.
- Renamed the misleading field to `evaluation_edges_excluded_from_eval`
  (1,482 host pairs removed from offline evaluation because they remain in
  construction via earlier events); `groups.json` and stats synchronized.
- Extended `verify_receipts.py` to parse `no_host_assets.txt`, including passed,
  skipped and duration, and compare it with `STATUS.json.no_host_assets`.
- Marked #1198/#1199 receipts as historical boundaries in final verification.

## Verification

- #1196: **53 passed in 8.04s**; no-host **49 passed, 4 skipped in 7.64s**
- #1197: **45 passed in 8.93s**; no-host **44 passed, 1 skipped in 9.17s**
- `verify_receipts.py` coverage for #1198-#1203, including no-host skipped counts.
- No training, Stage2/3/4, SID export, evaluation or replay.
