Issue #1200 corrections applied (no training).

- Balanced Forman formula now matches the reference exactly: C4=0, triangle=0.5, bridge=-4/3; exact truth tests added.
- Construction excludes evaluation keys; support/recovery use disjoint train-only slices with history length plus frozen row index; host k=9.
- Real sparse-matrix backfill weights asserted, not just metadata.
- #1196: 51 passed in 7.61s; no-host 48 passed, 3 skipped in 8.38s.
- #1197 tests isolate synthetic cases; labels and receipt refreshed.
- All #1193-#1197 receipts pass current and --historical.
- No Stage2/3/4, SID export, evaluation, replay or training.
