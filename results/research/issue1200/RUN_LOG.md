# Issue #1200 run log

1. Compared candidate at `29e1cd7dd8` with the reference: old C4 was `0.5`;
   new candidate gives `0` with the documented formula.
2. Replaced full-graph composition with `construction_graph` from pre-last-two
   train rows and excluded every evaluation key.
3. Added exact curvature truth tests and real sparse-matrix backfill tests;
   retained a host-free path for all synthetic tests.
4. Rebuilt groups/targets: k=9, groups 2/3 67,134 edges.
5. Commands and logs:
   - `stage2_RQ-VAE/TIGER_2018_graphm4_bffallback_rq/build_issue1196.py`
     -> `build_issue1196.txt`
   - `python3.9 -m pytest tests -q` -> `pytest_full.txt` (51 passed, 7.61s)
   - `python3.9 -m pytest results/research/issue1196/tests -q`
     -> `pytest_reference.txt` (6 passed, 1.42s)
   - no-host candidate -> `no_host_assets.txt` (48 passed, 3 skipped, 8.38s)
6. No Stage2/SID/Stage3/Stage4/R2/training/evaluation/replay.
