# Issue #1098 layered diagnosis

## Finding

v39 node potential made the L1 failure worse, not better:

- L1 10,490 (Phase1 11,604; -1,114);
- L2 2,937 (-795);
- L3 2,379 (-409);
- full 1,888 (-248);
- L3|L2 0.8100 (+0.0630 vs Phase1).

The conditional L3|L2 gain is real but far too small to compensate for the
prefix loss.  The node-factor hypothesis "preserve relative order and reduce L1
drift" is refuted.

## Hypothesis status

| id | status | evidence |
|---|---|---|
| H16 (L1 loss <=100/full positive) | REFUTED | L1 loss 1,114; full 1,888 |
| H17 (node-factor reduces L1 drift) | REFUTED | L1 -1,114 vs Phase1 |
| H18 (any edge-weight structure harmful) | SUPPORTED | v24/v25/v26/v38/v39 all negative |

## Decision

Permanently stop the curvature edge-weight family (single-hop, two-scale,
two-hop, node-potential, L1/L3 variants).  No gain/gamma/L1-strength/top-k/
schedule/hop/parameter/structure scan.  A future attempt requires a new
high-level hypothesis and a new first-stage implementation.
