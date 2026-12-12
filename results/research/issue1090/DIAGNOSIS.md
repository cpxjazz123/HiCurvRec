# Issue #1090 diagnosis - m4-v2 residual pilot

## Phenomenon

m4-v1 additive L3 bias was negative (full 1,970), with L1/L2 gains but L3|L2
0.6841 vs Phase 1 0.7555.  #1089 replaces that bias with a pure-manifold
residual target and lowers L1 strength to 0.05.  This is the first pilot of
that implementation.

## Hypotheses

| id | statement | status before run |
|---|---|---|
| H7 | The L3 residual target fixes L2→L3 without an additive bias. | UNTESTED |
| H8 | L1 strength 0.05 avoids the L1→L2 regression. | UNTESTED |
| H9 | Any L3 curvature supervision is harmful on m4. | UNTESTED |

## Six questions

1. **Problem:** can a residual target recover L3/L3|L2 while keeping L1/L2?
2. **Evidence:** v1's L3|L2 loss and the first-loss split; #1089 implementation.
3. **Mechanism:** residual is a detached L3 codebook target; no distance bias.
4. **Difference:** no L3 additive bias; L1 0.1→0.05; residual target only.
5. **Metric:** full > 2,021, L1/L2 >= Phase 1, L3|L2 > 0.6841.
6. **Knowledge if negative:** stop m4; no wedge/ffl/m3.

Owner acceptance: Stage3 count-only/layer_hits only; no trace needed.
