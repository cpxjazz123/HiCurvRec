# Issue #587 diagnosis — missing division by RANK in s_iso

## Confirmed defect

`#586` used
`s_iso = sqrt(mean_i ||raw_i - mu||_2^2)` (row-wise L2 RMS).  The design
defined the per-element global RMS
`s_iso = sqrt(mean_{i,j}(raw_ij - mu_j)^2)`.  The missing division by
`RANK=32` makes each coordinate `sqrt(32)=5.657x` too small and reduces the
mean column variance from 1.0 to 1/32.

Evidence: `#586` target `column_var_min/max` sums to about 1.0 over 32 columns;
the repaired v2 target has mean column variance 1.0.

## Hypotheses

| id | statement | status | evidence |
|---|---|---|---|
| H1 | The missing 1/RANK is the cause of the #586 collapse | `SUPPORTED` | s_iso 0.02809 -> 0.004966; collision 0.0855 -> 0.0442 |
| H2 | The repaired scale recovers gate A | `REFUTED` | 2,411 < 2,481 |
| H3 | The repaired scale recovers #579 | `REFUTED` | 2,411 vs 2,610 |

## Six questions

1. **Problem.** Does correcting the isotropic scale alone recover the #586
   regression?
2. **Evidence.** The target mean column variance is now 1.0 and collision
   improves from 0.0855 to 0.0442, but remains above #579's 0.0366.
3. **Mechanism.** Divide by `RANK` in `s_iso`; no other change.
4. **Difference.** Pure scale fix, not a new kernel.
5. **Metrics.** Gate A/B hits, mean column variance, collision.
6. **Knowledge.** The scale defect explains most of #586's collision damage but
   not the residual gap to #579.

Gate B was not run because gate A failed.
