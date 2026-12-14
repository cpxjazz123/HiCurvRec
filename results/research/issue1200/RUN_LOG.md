# Issue #1200 run log

1. Corrected Balanced Forman formula and added exact-value tests.
2. Kept construction on early train rows; excluded evaluation keys; support/eval
   keys disjoint with deterministic row-order tie-breaker.
3. Added sparse-matrix backfill weight assertions.
4. Rebuilt host groups (k=9) and refreshed #1196/#1197/#1199 receipts.
5. Verified current and historical receipts; no training.

- Full pytest log: **51 passed in 7.36s**; focused reference: 6 passed in 1.63s.
