# Issue #478 run log

- Mode: `FROZEN`; code acceptance only, no Stage2/Stage3/replay.
- Added `structureless_kmeans` fallback for eligible L2 codes whose induced
  graph has no internal edges: `KMeans(n_clusters=2, n_init=10, random_state=42)`
  on member residuals, marked with `projected_edge_density=0`.
- Added coverage receipt fields; `fiedler + structureless + skipped = eligible`.
- Real evidence: 25 eligible = 17 graph + 8 structureless + 0 skipped; members
  948 = 668 + 280 + 0; 281 → 231 → 256 centers; duplicates 0.
- Tests: 39 passed; loss/grad equal; four-rank DDP passed.
- No training, replay, SID export or score read executed.

- Candidate/evidence commits `c6d3e3a` and `4c0f5e4`; no training.
