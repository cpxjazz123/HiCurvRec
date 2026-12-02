# Issue #466 diagnosis

## Observation

The Issue reports L2 as the largest absolute loss after L1: 3,515 first-drop
rows in R2 163, conditional L2 `0.4622`; in the same-run R2 117 trace, 1,929
of 7,296 L2 first-drops have target local rank `<5` but are removed by
cross-parent beam competition. L1 is already covered by #460/#463/#465; this
Issue targets **L2 assignment**, not a new loss.

Previous structure signals occupied triangle closure (tau), induced roles,
local bridge, k-core, directed asymmetry and neighbour degree dispersion. The
new signal is the **strongest incident-edge triangle support** (`truss`), which
is distinct from tau's neighborhood-average closure.

## Competing hypotheses

| ID | Hypothesis | Status before implementation | Evidence |
|---|---|---|---|
| H1 | L2 is a real assignment/target beyond L1 | SUPPORTED | Issue counts; trace evidence |
| H2 | Truss is just degree/popularity | REFUTED as sufficient | Spearman `0.4141`; within-degree std non-zero; degree replacement sequence differs |
| H3 | Truss is the same quantity as tau | REFUTED | Spearman `0.9312 < 1`; truss uses max edge support, tau averages all neighbor pairs |
| H4 | Edge-support multiset permutation leaves truss unchanged | REFUTED | 9,771/9,882 rows change; mean |Δ| `2.7563` |
| H5 | L2 item×code bias at eta=0.01 changes L2 hard choices without touching L1/L3 tokens on a constructed batch | UNTESTED before code | seed 5 batch: L2 2 changes, L1/L3 0 |
| H6 | Export after clearing the prior describes the unbiased SID | RESOLVED by test | clear-before-export and consistency assertions |

## Six pre-training questions

1. **Problem?** L2 is the second-largest absolute first-drop class; L1 methods
   already exist.
2. **Evidence?** 3,515 L2 first-drops and 1,929 L2 rank<5 beam losses in the
   reported run.
3. **Why this mechanism?** The L2 cost has no structural item×code term. A
   detached truss-conditioned bias changes which L2 code a residual receives
   without adding a loss or head.
4. **Difference from #456/#460/#463/#465?** Those used tau, k-core, directed
   asymmetry or degree dispersion at L1/L2; this uses strongest-edge truss only
   at L2.
5. **Metric?** Code acceptance: known truss, tau/degree controls, zero-eta
   bitwise baseline, non-zero L2 change with finite gradients, masked/zero-mass
   safety, DDP, export consistency. ER and margin are documented but not trained.
6. **If it fails?** A tau-identical or degree-only control would invalidate the
   signal; a loss/gradient divergence would invalidate the framework claim.

## Known limitation

The L2 hard token change alters the residual to L3. The Issue's batch-level
L1/L3 equality is checked on seed 5 with fixed `eta=0.01`; general downstream
invariance is not claimed. No Stage2/Stage3 or recall result is produced here.
