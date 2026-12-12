# Issue #1094 diagnosis - v38 two-hop pilot

## Phenomenon

v36 is the only positive recip arm (full 2,142) but conditional transitions are
poor; v38 replaces single-hop edge weighting with curvature-gated two-hop paths
to add long-range connections.  This is the first pilot of #1093.

## Hypotheses

| id | statement | status before run |
|---|---|---|
| H13 | Two-hop paths improve recip L2→L3/full. | UNTESTED |
| H14 | The curvature gate is required; un-gated paths add noise. | UNTESTED |
| H15 | Single-hop weighting is structurally insufficient. | UNTESTED |

## Six questions

1. **Problem:** improve recip long-range structure without parameter sweeps.
2. **Evidence:** v36 weak positive and layer transition losses.
3. **Mechanism:** W2 adds two-hop paths; gate from pure-manifold curvatures.
4. **Difference:** whole target is T_on, no L1/L3 auxiliary branches.
5. **Metric:** full > 2,136; layer diagnostics.
6. **Knowledge if negative:** stop two-hop family; no more parameter variants.

Owner acceptance: Stage3 count-only/layer_hits only; no trace.
