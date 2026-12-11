# Issue #1065 diagnosis (pre-run)

## Inherited failure

#1063 v26: L1 12,290 (+686 vs Phase 1), L2 4,235 (+503), but L3 2,729 and
`L3|L2` 0.6444 (Phase 1 0.7471); full 2,072 (-64). The L1 signal worked and the
bottleneck moved to L3 refinement.

## Competing explanations

| id | explanation | status before run |
|---|---|---|
| H1 | v26's gated L3 signal restores L3|L2 without sacrificing L1/L2. | UNTESTED |
| H2 | L3 is capacity-limited; a cost bias cannot recover conditional retention. | UNTESTED |
| H0 | The L3 signal is neutral or harmful. | UNTESTED |

## Six questions

1. **Problem:** recover L3 refinement while keeping v26's L1 gain.
2. **Evidence:** #1063 layer diagnosis isolates the loss at L3|L2 (-0.1027).
3. **Mechanism:** gated L3 cost bias from the frozen target local context; only
   graph-unusual items are biased, base Sinkhorn remains.
4. **Difference:** v26 changed L1 only; v27 leaves L1/L2 and Sinkhorn unchanged,
   and targets L3 boundaries.
5. **Metric:** full > 2,136 and L3|L2 recovery; L1/L2 not degraded.
6. **Knowledge if it fails:** distinguishes L3-cost limitation from L1/target
   damage; the layer diagnosis becomes the next input.

## Boundary

No Stage4/R2; no other motif; no replay; no second seed; no model/frozen-target
rewrite beyond the documented export adapter.
