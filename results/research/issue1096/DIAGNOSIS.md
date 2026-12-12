# Issue #1096 diagnosis - recip v39 node curvature potential

## Trigger

v38 two-hop was negative with L1 first-loss +196; the diagnosis is target-wide
drift starting at L1.  v39 replaces pairwise edge curvature with a node-factor
potential, which preserves the relative order of edges within one neighbourhood.

## Hypothesis

| id | statement | status |
|---|---|---|
| H16 | Node curvature potential keeps L1 loss <=100 vs Phase1 and improves full above 2,136. | UNTESTED |
| H17 | Node-factor edge weights preserve relative neighbourhood order, unlike pairwise kernels. | UNTESTED |
| H18 | Any edge-weight structure remains harmful on recip. | UNTESTED |

## Node scalar

The calibration has no per-node curvature field; `c_i` is the CANP scalar
curvature score from the frozen issue729 calibration:

```
u_i,k = ||raw_i[k*8:(k+1)*8]|| / block_scales[k]
c_i   = u_i @ (curvatures / (||curvatures|| + eps))
```

This is a signed per-node scalar; positive and negative values are present.

## Six questions

1. **Problem:** reduce L1 drift seen in v38 without a new parameter.
2. **Evidence:** v38 L1 -196; pairwise kernel changes relative edge order.
3. **Mechanism:** K_ij=exp(-(|c_i|+|c_j|)) is a node-factor; edges from the same
   node share one multiplier.
4. **Difference:** no pairwise difference/product, no two-hop, no L1/L3 branch.
5. **Metric (later pilot only):** full >2,136; L1 loss <=100; layer diagnosis.
6. **Knowledge if negative:** permanently stop edge-weight family.

No Stage2/SID/Stage3/Stage4/R2 in this issue.
