# Issue #1202 run log

1. Replaced global support-key deletion with event/row-level construction.
2. Added `build_payload`/builder entry tests requiring k>0, unequal group sizes,
   and support/evaluation event isolation.
3. Rebuilt `results/research/issue1196`.
4. `python3.9 -m pytest tests -q` -> `pytest_full.txt`: 52 passed, 27.39s.
5. `python3.9 -m pytest results/research/issue1196/tests -q` ->
   `pytest_reference.txt`: 6 passed, 1.60s.
6. no-host candidate -> `no_host_assets.txt`: 48 passed, 4 skipped, 6.92s.
7. No Stage2/SID/Stage3/Stage4/R2/training/Stage3 evaluation/replay.
