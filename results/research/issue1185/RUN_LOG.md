# Issue #1185 run log

- **Mode:** Stage-2 only, no training.
- **Full v63 suite:** 98 passed in 42.05s.
- **Targeted v63 tests:** 23 passed in 38.26s.
- **Receipt tests:** 4 passed in 0.15s.
- **#1184 logs:** `pytest_full.txt` and `pytest_v63_full.txt` are byte-identical.
- **Negative tests:** duplicate removed; startup source-mismatch path covered.
- **Not run:** training, Stage2 launch, Stage3, Stage4, R2, replay, rerank,
  postprocess.
