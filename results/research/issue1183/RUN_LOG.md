# Issue #1183 run log

- **Mode:** Stage-2 only, no training.
- **Full v63 suite:** 97 passed in 52.10s.
- **Targeted v63 tests:** 22 passed in 16.99s.
- **Receipt tests:** 4 passed in 0.20s.
- **Receipt cleanup:** `.log` paths removed; `.txt` logs tracked.
- **Snapshot binding:** git commit, source digest and snapshot file hashes are
  checked fail-closed.
- **Not run:** training, Stage2 launch, Stage3, Stage4, R2, replay, rerank,
  postprocess.
