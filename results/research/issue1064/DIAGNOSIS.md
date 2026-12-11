# Issue #1064 diagnosis

## Inherited failure

#1063 v26: L1 12,290 (+686 vs Phase 1) and L2 4,235 (+503), but L3 2,729
(-59) and `L3|L2` 0.6444 vs 0.7471; full 2,072 (-64). The L1 signal worked and
moved the bottleneck to L3 refinement.

## Competing explanations

| id | explanation | status |
|---|---|---|
| H1 | v26's stronger L1/L2 survivor sets contain graph-boundary items whose L3 codes need a local-role correction. | UNTESTED |
| H2 | A gated L3 bias, active only on unusual local target context, can change L3 without touching the successful L1/L2 path. | UNTESTED (implementation) |
| H0 | L3 is already at its capacity; any L3 bias is neutral or harmful. | UNTESTED |

## Six questions

1. **Problem:** restore L3 conditional retention while preserving v26's L1 gain.
2. **Evidence:** #1063 layer diagnosis shows L1/L2 improved and L3|L2 fell by
   0.1027; full is limited by L3.
3. **Mechanism:** a gated L3 cost bias from the frozen target local context,
   applied only to the last-level Sinkhorn cost.
4. **Difference:** v26 changed L1 only; v27 leaves L1/L2 and the base Sinkhorn
   rule intact, and only corrects graph-unusual L3 boundaries.
5. **Metric:** this issue has no training metric; it must pass g=0, gate,
   L1/L2 invariance, mutation, model-identity and export-load checks.
6. **Knowledge if later training fails:** distinguishes an L3-cost limitation
   from target/L1 damage; the L3 diagnosis becomes the next input.
