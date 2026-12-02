# Issue #460 diagnosis

## Observation

The issue reports L2 first-drop = 3515 rows for R2 163, the largest absolute
loss after L1; conditional L2|L1 is 0.4622. Structural signals previously placed
at L1 drove collision into the invalid region. This motivates a L2 item×code
allocation term and an explicit occupancy guard.

## Competing hypotheses

| ID | Hypothesis | Status before implementation | Evidence |
|---|---|---|---|
| H1 | L2 assignment has no shell-role signal, so a role bias can change L2 choices | UNTESTED | issue counts only; no probe |
| H2 | k-core role is only a degree proxy, so item×code bias adds nothing beyond degree | UNTESTED | requires Spearman/within-degree variance and degree-replacement comparison |
| H3 | A bias at L2 inevitably changes L1/L3 assignment paths and is out of scope | UNTESTED | L1/L3 costs have no new term; a cascade through residual is possible and must be measured for the test batch |
| H4 | Export statistics remain valid if the mechanism is cleared before export | RESOLVED by design review | #458 path: clear mechanism state, then recompute/assert export stats |

## Six pre-training questions

1. **Problem?** L2 entry loss of the graphcoord run.
2. **Evidence?** 3515 rows first drop at L2, conditional L2 0.4622, and L1
   structural terms previously broke collision validity.
3. **Why this mechanism?** A role-conditioned item×code cost changes which L2
   code a residual receives; it is not a scalar code shift and does not add an
   output head.
4. **Difference from #406/#412/#414?** Those used L2 readout regression or
   codebook initialization; this changes the L2 assignment cost.
5. **Metric?** Code-level acceptance here; future Stage3 R@10 is the scientific
   metric but is not authorized.
6. **If it fails?** We learn whether shell role is non-degree information and
   whether L2 cost can be altered without touching L1/L3 mechanism paths; that
   narrows the next mechanism.

## Known limitation

L2 change propagates through the residual to L3. The acceptance test checks L1
and L3 *mechanism paths* and a constructed batch; it does not assert universal
L3 token invariance.
