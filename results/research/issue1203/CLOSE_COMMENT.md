Issue #1203 completed without training.

- Added actual `build_issue1196.main()` end-to-end test verifying group graph/target files and SHA-256 values.
- Renamed `evaluation_edges_excluded_from_construction` to `evaluation_edges_excluded_from_eval` and synchronized stats.
- Extended `verify_receipts.py` to validate `no_host_assets.txt` passed/skipped/duration against STATUS.
- #1196 53 passed in 8.04s / no-host 49 passed, 4 skipped in 7.64s.
- #1197 45 passed in 8.93s; #1198-#1203 receipts checked; no training/Stage2/3/4/SID/eval/replay.
