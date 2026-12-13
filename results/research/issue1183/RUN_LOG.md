# Issue #1183 run log

- **Mode:** Stage-2 only, no training.
- **Full v63 suite:** 94 passed in 26.80s.
- **Targeted v63 tests:** 19 passed in 16.32s.
- **Receipt tests:** 3 passed in 0.09s.
- **Receipt cleanup:** `.log` paths removed; `.txt` logs tracked.
- **Snapshot binding:** git commit, source digest and snapshot file hashes are
  checked fail-closed.
- **Not run:** training, Stage2 launch, Stage3, Stage4, R2, replay, rerank,
  postprocess.
