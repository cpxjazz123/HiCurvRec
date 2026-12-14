Issue #1202 corrections applied without training.

- Event-level split: construction uses early train rows; evaluation keys excluded; support/evaluation disjoint.
- Host k=7; groups 2/3 both 68,927 edges with 7 uniform backfills; group3 target SHA-256 `e7f803a6...`.
- Main builder wiring test now calls `build_issue1196.main()` with a non-empty backfill.
- #1196 52 passed in 27.39s; no-host 48 passed, 4 skipped in 6.92s.
- No Stage2/3/4, SID export, evaluation, replay or training.
