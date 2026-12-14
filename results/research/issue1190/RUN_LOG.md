# Issue #1190 run log

- **Mode:** Stage-2 implementation only, no training.
- **Full v64 suite:** 80 passed in 62.55s.
- **Focused Forman tests:** 16 passed in 4.90s.
- **#1188 full logs:** both `pytest_full.txt` and `pytest_v64_full.txt` are 80/62.55.
- **Coverage:** C5 all-zero F, 8-graph truth table, F=0 end-to-end build_target.
- **Not run:** training, Stage2/3/4, R2, evaluation, replay, rerank,
  postprocess.
