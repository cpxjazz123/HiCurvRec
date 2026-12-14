Issue #1202 completed without training.

- Event-level split restored: construction uses early train rows and excludes evaluation keys; support/evaluation are disjoint (support overlap 2,104 is from earlier events, not the support rows).
- Host k=7; groups 2/3 both 68,927 edges with 7 uniform backfills; target hashes differ (group3 `e7f803a6...`).
- Added end-to-end `build_issue1196.main()` wiring test with non-empty backfill.
- #1196 52 passed in 27.39s / no-host 48+3 skipped; #1197 45 passed in 8.93s.
- #1196/#1197/#1200/#1201 receipts pass; no training/Stage2/3/4/SID/eval/replay.
