# Issue #1203 run log

1. Added actual `main()` output/SHA test.
2. Renamed evaluation overlap field to `evaluation_edges_excluded_from_eval`.
3. Added no-host skipped-count verifier regression.
4. Marked #1199 historical/superseded.
5. `python3.9 -m pytest tests -q` -> `pytest_full.txt`: 53 passed, 8.04s.
6. reference -> `pytest_reference.txt`: 6 passed, 1.59s.
7. no-host -> `no_host_assets.txt`: 49 passed, 4 skipped, 7.64s.
8. No Stage2/SID/Stage3/Stage4/R2/training/Stage3 evaluation/replay.
