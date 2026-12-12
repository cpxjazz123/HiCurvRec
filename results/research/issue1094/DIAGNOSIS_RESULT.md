# Issue #1094 layered diagnosis

## Finding

The two-hop graph was active: W2 added 101,352 edges, W' had 108,508 edges,
max normalized to 1, positive and symmetric.  Nevertheless:
- L1 fell 196 vs Phase 1;
- L2 fell 109;
- L3 fell 103;
- full fell 40 (2,096 <= 2,136).

The loss is broad across layers, not a single L2→L3 failure.  Adding two-hop
paths changed the diffusion target globally and hurt prefix allocation.

## Hypothesis status

| id | status | evidence |
|---|---|---|
| H13 (two-hop improves recip) | REFUTED | full 2,096 < 2,136 |
| H14 (curvature gate required) | UNTESTED | gate-on only in this pilot |
| H15 (single-hop structurally insufficient) | INCONCLUSIVE | two-hop negative; single-hop remains weak positive |

## Decision

Stop two-hop diffusion family.  No parameter variants; family-level review only.
