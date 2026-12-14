# Issue #1196 report: Balanced Forman bottleneck backfill (Stage-2 only, no training)

## Pipeline

- Exact Balanced Forman curvature:
  `F=2/du+2/dv-2 +(2/q)*(s1+s2-1)+(1/p)*s1`, with `p=min(du,dv)`,
  `q=max(du,dv)`, `s1` triangles, `s2` simple 4-cycles; `min degree <=1` gives 0.
- Construction uses train rows before each user's last two rows and excludes all
  evaluation transition keys. Support uses the penultimate row; recovery uses
  the final row; support/evaluation keys are disjoint and no val/test is read.
- Zero-support filtered edges are never selected. Groups 2 and 3 backfill the
  same number of edges with identical uniform weight 1.

## Host results

- construction 73,083 edges; support edges in construction 2,104; evaluation
  keys excluded 21,671.
- base 67,125 edges; filtered 5,958; low-curvature 1,854; k=9.
- groups 2/3 both 67,134 edges; exact count/weight match.
- group 1/2/3 target SHAs: `83907f3f...`, `156858b2...`, `4f6dbb74...`.
- offline recovery pairs 19,237 / 19,253 / 19,237; R@10
  `0.011540 / 0.009921 / 0.011696`; mean rank `5.586 / 5.435 / 5.640`.
  These are offline diagnostics, not Stage3 metrics.

## Verification

- `python3.9 -m pytest tests -q`: **51 passed in 7.36s**
- no-host: **48 passed, 3 skipped in 7.80s**
- Exact truth tests cover C4=0, triangle=0.5, bridge=-4/3, and real sparse
  matrix backfill weights.
- No Stage2/SID/Stage3/Stage4/training/evaluation/replay.
