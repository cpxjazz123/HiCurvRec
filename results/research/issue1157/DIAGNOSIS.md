# Issue #1157 diagnosis - why the region closes

## Observed

- `v60g` passed every export/protocol check: token L1 0/9,922 mismatch,
  `stage2_changed=0`, no export rewrite, no collapse, 1000/150 epochs.
- Behavior: L1 10,410 (-1,194), L2 2,982 (-750), L3 2,375 (-413), full 1,857
  (-279); L3|L2 +0.049393, L2|L1 -0.035158.
- The variant family repeatedly shows L3|L2 improvement with L1 degradation and
  a full-hit loss.

## Competing explanations

| id | explanation | status | evidence |
|---|---|---|---|
| H1 | Frozen L1 token table guarantees frozen Stage3 L1 hit count. | REFUTED | token table 0/9,922 but behavioral L1 10,410 |
| H2 | The v60 family has a positive full-hit mechanism. | REFUTED | v60g 1,857, v60e invalid; family ledger all below 2,136 |
| H3 | The v60g run is invalid because the SID token table changed. | REFUTED | export 0/9,922 mismatch |
| H4 | The v60g run is a valid negative under the actual gate split. | SUPPORTED | token freeze passed; full <= 2,136 |
| H5 | L3 refinement can be improved while L1/full regress. | SUPPORTED | L3|L2 +0.0494, L1 -1,194, full -279 |
| H6 | Pure-query attribution is available under COUNT_ONLY. | REFUTED | no per-query predictions; `ATTRIBUTION_UNDERPOWERED` |

## Knowledge gained

The Stage-2 curvature prefix/residual route changes the joint SID distribution
in a way that can improve conditional L3 refinement while losing first-hop
behavior and total hits. The export token freeze is necessary but not sufficient
for behavioral L1 preservation. Future attribution must separate token identity
from generator behavior and must capture per-query outputs before claiming a
half-split effect.
