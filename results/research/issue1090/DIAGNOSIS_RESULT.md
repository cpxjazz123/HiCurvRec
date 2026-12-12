# Issue #1090 layered diagnosis

## What improved

The pure-manifold L3 residual recovered the conditional L3|L2 transition lost by
the additive bias: 0.6841 -> 0.7465 (+0.0624).  L3 hits also rose by 24 vs v1.
L1 is +260 vs Phase 1 and L2 is exactly equal, so lowering L1 strength to 0.05
removed the L1→L2 regression seen at 0.1.

## What failed

L3 remains 30 hits below Phase 1, and full is 64 below.  The residual is close
to Phase 1 but does not create a net gain; the L3 residual mechanism is not
sufficient to recover the full budget.

## Hypothesis status

| id | status | evidence |
|---|---|---|
| H7 (residual fixes L2→L3) | INCONCLUSIVE | L3\|L2 +0.0624 vs v1, still -0.0090 vs Phase 1 |
| H8 (L1 0.05 avoids L1→L2 regression) | SUPPORTED | L1 +260, L2 equal vs Phase 1 |
| H9 (any L3 supervision harmful) | INCONCLUSIVE | conditional improved but full still negative |

## Decision

Stop m4.  Do not implement wedge/ffl/m3.  Any future attempt needs a different
L3 mechanism, not another residual/bias variant on this line.
