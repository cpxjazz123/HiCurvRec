# Issue #1196 corrected implementation (issue #1200)

## Formula

For an original edge `(u,v)` with `p=min(du,dv)`, `q=max(du,dv)`, triangle
count `s1`, and simple 4-cycle count `s2`:

```
F(u,v) = 2/du + 2/dv - 2 + (2/q)*(s1 + s2 - 1) + (1/p)*s1
```

Edges with `min(du,dv) <= 1` are assigned `0.0`.  This exactly matches
`results/research/issue1196/balanced_forman.py`; a `C4` edge is `0`, a triangle
edge is `0.5`, and a multi-neighbour bridge is negative.

## Split and construction isolation

- Construction: `construction_graph` uses train rows before each user's last
  two rows and explicitly excludes every evaluation transition key.
- Support: penultimate row per user, sorted by training history length with the frozen train row index as a deterministic tie-breaker.
- Offline recovery: final row per user; support/evaluation global keys are
  disjoint.  Evaluation keys are excluded from construction.
- Host: support edges present in construction 0; evaluation keys excluded
  21,671; construction edges 70,979.  No validation/test data is read.

## Matched groups

- base 64,386 edges; filtered 6,593; low-curvature 2,116; positive-support
  low-curvature candidates `k=0`.
- groups 2/3 both 64,386 edges with 0 backfill edges (k=0); exact
  count and weight distribution.
- group 3 target SHA-256 `d4e594456cd8aed80b516a5e44fd030665add276d5a00391bc5b4d0e423973d0`,
  digest `80926cb7816467bafa9de0c4bd31b81a930e26c91c402cf8648ce7b1ea17e743` from `groups_stats.json`.
- Offline recovery pairs 19,093 / 19,093 / 19,093; R@10
  0.009323 / 0.009323 / 0.009323; mean rank 5.303 / 5.303 / 5.303.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.
