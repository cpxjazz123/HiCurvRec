# Issue #1196 run log (no training)

1. Event-level construction uses early train rows; evaluation keys excluded;
   support/evaluation slices disjoint.
2. Rebuilt host groups: construction 74,565; k=7; 1,482 evaluation overlaps.
3. Added actual `build_issue1196.main()` file/SHA test.
4. `python3.9 -m pytest tests -q`: **53 passed in 73.61s**.
5. No-host: **49 passed, 4 skipped in 7.91s**.
6. No training, evaluation, SID export or replay.
