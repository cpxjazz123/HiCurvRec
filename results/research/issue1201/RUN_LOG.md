# Issue #1201 run log

1. `build_issue1196.py` uses `excluded_slice_edges(support, evaluation)` and
   hard-fails on either held-out intersection.
2. Rebuilt host groups and targets; construction 70,979, support overlap 0,
   evaluation overlap 0, k=0.
3. `python3.9 -m pytest tests -q` -> `pytest_full.txt`: 51 passed, 6.81s.
4. `python3.9 -m pytest results/research/issue1196/tests -q` ->
   `pytest_reference.txt`: 6 passed, 1.69s.
5. no-host candidate -> `no_host_assets.txt`: 48 passed, 3 skipped, 7.32s.
6. No Stage2/SID/Stage3/Stage4/R2/training/Stage3 evaluation/replay.
