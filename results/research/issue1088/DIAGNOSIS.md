# Issue #1088 diagnosis - m4-v2 lambda3=0.05

## Phenomenon

m4-v1 was negative: full 1,970 vs Phase 1 2,021, while L1/L2 improved
(11,667/3,615) and L3|L2 fell to 0.6841 (Phase 1 0.7555).  The loss is
concentrated at the L2→L3 transition.

## Competing hypotheses

| id | statement | status |
|---|---|---|
| H4 | `lambda3=0.1` over-shrinks L3 toward the neighbourhood context; halving it to 0.05 restores L3/L3|L2 and full. | UNTESTED |
| H5 | The L3 curvature-neighbourhood bias is structurally wrong for m4; any positive lambda3 is harmful. | UNTESTED |
| H6 | The L1 prior alone is the useful part; lambda3=0 is the best m4 variant. | UNTESTED (m4-v3 reserved) |

## Why 0.05

The v1 bias is `-lambda3 * d2/mean`; lowering lambda3 monotonically shrinks the
same additive term without changing the target, graph, calibration, gate, or L1
prior.  This is the smallest pre-registered change that tests the over-shrink
explanation.  It is not a hyperparameter sweep: the issue fixes 0.05, and if
negative the next step is the pre-registered 0.0 ablation, not another value.

## Six pre-training questions

1. **Problem:** recover the L3 conditional conversion lost by v1 without giving
   up its L1/L2 gains.
2. **Evidence:** v1 L1/L2 gains and L3|L2 loss; the only changed training term is
   the L3 additive bias.
3. **Mechanism:** halve the bias amplitude while keeping `T_on`, m4 graph and
   calibration fixed.
4. **Difference from v1:** exactly `lambda3 0.1 -> 0.05`; L1 remains 0.1.
5. **Metric:** later pilot full > 2,021, L1/L2 >= Phase 1, L3|L2 improves.
6. **Knowledge if negative:** the L3 term is not rescued by a smaller positive
   weight; proceed to the pre-registered lambda3=0.0 ablation, then stop m4 if
   still negative.

No Stage2/SID/Stage3/Stage4/R2 in this issue.
