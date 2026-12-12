# Issue #1089 diagnosis - m4 L3 residual replacement

## Phenomenon

m4-v1 (L3 additive bias, lambda3=0.1) was negative: full 1,970 vs Phase 1
2,021; L1/L2 rose but L3|L2 fell to 0.6841.  #1087's first-loss decomposition
shows L1→L2 +1,037 and L2→L3 +324, so the L1 prior at 0.1 is also too strong
and the L3 bias is not the right mechanism.

## Competing hypotheses

| id | statement | status |
|---|---|---|
| H7 | Replacing the L3 bias with a pure-manifold residual target fixes L2→L3 without disturbing L1/L2. | UNTESTED |
| H8 | The L1 prior at 0.1 changes L1 allocation and worsens L1→L2; 0.05 is required. | UNTESTED |
| H9 | Any L3 curvature supervision is harmful on m4. | UNTESTED |

## Six pre-training questions

1. **Problem:** recover L2→L3 conversion while retaining the L1 prior.
2. **Evidence:** v1 L3|L2 drop and the first-loss split; the L3 additive bias is
   the only L3 change in v1.
3. **Mechanism:** keep `T_on`/`W'`; use `r=T_on-T_phase1` as an L3 codebook
   regression target, not a distance bias; lower L1 strength to 0.05.
4. **Difference from v1:** no additive L3 bias; residual target is a detached
   constant and never used at inference/export; L1 0.1→0.05.
5. **Metric:** later pilot full > 2,021, L1/L2 >= Phase 1, L3|L2 improves.
6. **Knowledge if negative:** stop m4; no wedge/ffl/m3.

No Stage2/SID/Stage3/Stage4/R2 in this issue.
