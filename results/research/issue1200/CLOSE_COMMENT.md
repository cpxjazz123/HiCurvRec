Issue #1200 completed without training.

- Balanced Forman formula aligned to reference; exact C4=0, triangle=0.5, bridge=-4/3 tests added.
- Construction uses early train rows and excludes evaluation keys; support/eval keys are disjoint; host k=9.
- Sparse matrix backfill weights asserted, not just metadata.
- #1196 51 passed; no-host 48 passed/3 skipped. #1197 45 passed; no-host 44 passed/1 skipped.
- All #1193-#1197 receipts pass current and --historical; no training/Stage2/3/4/SID/eval/replay.
