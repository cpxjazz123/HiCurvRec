# Issue #1196 run log (no training)

1. Excluded both support and evaluation edges from construction and asserted
   zero overlap.
2. Rebuilt host groups: k=0, support overlap 0, evaluation overlap 0.
3. `python3.9 -m pytest tests -q`: **51 passed in 7.61s**.
4. No-host: **48 passed, 3 skipped in 7.49s**.
5. No training, evaluation, SID export or replay.
