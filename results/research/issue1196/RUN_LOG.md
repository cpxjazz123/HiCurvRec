# Issue #1196 run log (no training)

1. Aligned Balanced Forman curvature with the reference formula and exact
   truth tests.
2. Kept train row order deterministic via explicit row index; support/evaluation
   keys are disjoint.
3. Rebuilt construction graph excluding evaluation keys; host k=9 positive
   low-curvature supported edges.
4. Rebuilt group graphs/targets and offline recovery.
5. `python3.9 -m pytest tests -q`: **51 passed in 7.36s**.
6. No-host: **48 passed, 3 skipped in 7.80s**.
7. No training, evaluation, SID export or replay.
