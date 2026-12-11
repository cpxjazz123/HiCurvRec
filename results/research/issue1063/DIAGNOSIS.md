# Issue #1063 diagnosis (pre-run)

## Inherited evidence

#1061 v25: full 2,028 vs 2,136; L1 10,309 vs 11,604. v25 changed 99.70% of L1
prefixes vs Phase 1 and recovered only 21.4% of v24's L1 deficit.
#1062 therefore removed the target-builder substitution: the Phase 1 target is
bitwise frozen and only the L1 cost receives a graph signal.

## Competing explanations for this run

| id | explanation | status before run |
|---|---|---|
| H1 | The v26 L1 cost signal recovers L1 while preserving the Phase 1 target. | UNTESTED |
| H2 | The signal is too weak (context only 2,052 valid target rows), so L1 remains below Phase 1. | UNTESTED |
| H0 | The signal is neutral or harms L1; full hits do not exceed 2,136. | UNTESTED |

## Six questions

1. **Problem:** test whether an L1-cost graph signal, with the Phase 1 target
   frozen, recovers the L1 survivors lost by v24/v25.
2. **Evidence:** #1061 isolates the remaining loss at L1 and shows the target
   builder was a confound; #1062 removes that confound and passes mechanism tests.
3. **Mechanism:** additive graph bias on the L1 distance matrix; local weights 1,
   long-range bounded kernel, neighbour context from the frozen target.
4. **Difference:** v24/v25 changed the target support; v26 keeps the target
   digest `49c1d01c...` and changes only L1 assignment.
5. **Metric:** full hits > 2,136 and L1 recovering to 11,604; L2/L3 not degraded.
6. **Knowledge if it fails:** separates target-support damage from L1-cost signal
   damage; the layer diagnosis becomes the next issue's required input.

## Boundary

No Stage4/R2; no other motif; no replay; no second seed; no model/frozen-target
rewrite beyond the documented export adapter.
