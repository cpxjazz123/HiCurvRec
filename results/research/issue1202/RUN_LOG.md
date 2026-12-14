# Issue #1202 run log

1. Restored event-level construction (early rows), excluding evaluation keys
   only; support/evaluation keys remain disjoint.
2. Rebuilt host groups: k=7, 74,565 construction edges, 1,482 evaluation keys
   excluded.
3. Updated host tests to require k>0, support overlap>0 and evaluation overlap>0.
4. Added main() wiring test with non-empty backfill and target injection.
5. Refreshed #1196/#1197/#1200/#1201 receipts.
6. No training, evaluation, SID export or replay.

- Full pytest log: **52 passed in 27.39s**; no-host **48 passed, 4 skipped in 6.92s**.
