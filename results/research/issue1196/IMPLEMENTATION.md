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
- Host: support edges present in construction 2,104; evaluation keys excluded
  21,671; construction edges 73,083.  No validation/test data is read.

## Matched groups

- base 67,125 edges; filtered 5,958; low-curvature 1,854; positive-support
  low-curvature candidates `k=9`.
- groups 2/3 both 67,134 edges with 9 uniform-weight-1 backfill edges; exact
  count and weight distribution.
- group 3 target SHA-256 `4f6dbb74b211a580cc4f11faf922eeaeac70fd3f587d960eaf800b30088282f0`,
  digest `4f64106b51d75bffc868bb799a6dc9f4722d88500ba6cf74e7d775a14b4463f7` from `groups_stats.json`.
- Offline recovery pairs 19,237 / 19,253 / 19,237; R@10
  0.011540 / 0.009921 / 0.011696; mean rank 5.586 / 5.435 / 5.640.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.
