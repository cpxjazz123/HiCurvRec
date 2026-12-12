# Issue #1093 diagnosis - recip v38 two-hop diffusion

## Phenomenon

v36 is a weak positive (full 2,142) with poor L1→L2 and L2→L3 transitions;
v37's L1 strength change alone is a parameter variant and is paused.  The
current edge-weight direction has no validated positive.

## Competing hypotheses

| id | statement | status |
|---|---|---|
| H13 | Curvature-gated two-hop paths add long-range connections and improve L2→L3/full. | UNTESTED |
| H14 | The curvature gate is required; un-gated two-hop paths add noise or over-smooth. | UNTESTED |
| H15 | Single-hop curvature weighting is structurally insufficient on recip. | UNTESTED |

## Six questions

1. **Problem:** improve recip long-range structure rather than retune single-hop weights.
2. **Evidence:** v36 layer transitions; v37-only is a parameter variant.
3. **Mechanism:** W2 paths connect nodes two hops apart; gate from pure-manifold
   curvatures; γ fixed at 0.5.
4. **Difference:** no L1 prior/L3 bias/residual; entire target is T_on.
5. **Metric:** later pilot full > 2,136, L2→L3/full layer diagnosis.
6. **Knowledge if negative:** stop the two-hop family; no more parameter variants.

No Stage2/SID/Stage3/Stage4/R2 in this issue.
