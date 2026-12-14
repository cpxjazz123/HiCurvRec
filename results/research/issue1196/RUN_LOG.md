# Issue #1196 run log (no training)

1. Event-level split: construction uses rows before each user's last two rows;
   evaluation keys are excluded; support/evaluation disjoint.
2. Rebuilt host groups: construction 74,565; k=7; 1,482 evaluation keys excluded.
3. `python3.9 -m pytest tests -q`: **52 passed in 27.39s**.
4. No-host: **48 passed, 4 skipped in 6.92s**.
5. No training, evaluation, SID export or replay.
