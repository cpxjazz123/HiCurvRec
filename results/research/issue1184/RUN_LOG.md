# Issue #1184 run log

- **Mode:** Stage-2 only, no training.
- **Full v63 suite:** 98 passed in 42.05s.
- **Targeted v63 tests:** 23 passed in 38.26s.
- **Receipt tests:** 4 passed in 0.15s.
- **Historical issue1180:** training=true, stage2=true; no metrics rewritten.
- **Negative tests:** missing git metadata, workspace commit mismatch and source
  snapshot mismatch all fail closed.
- **Not run:** training, Stage2 launch, Stage3, Stage4, R2, replay, rerank,
  postprocess.
