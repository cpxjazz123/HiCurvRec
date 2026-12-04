# Issue #626 diagnosis (BoundedDualKernelRQ v2)

## Defect and fix
`_kernel_pair` multiplied the shared Gaussian exponent by `beta` for the decay branch and then multiplied by `beta` again outside, yielding `(1-beta) + beta*phi_beta(d)` instead of `(1-beta) + beta*phi(d)`. The candidate now uses the shared exponent exactly; the regression test asserts both branches equal `1 + beta*phi` and `(1-beta) + beta*phi` at mid-range distances.

## Result
- Repaired kernel stats: `kernel_hyp_min=0.400997`, `kernel_weight_mean=0.760291` (was `0.461526` / `0.846053`).
- Stage2 `final_collision=0.031647`; Stage3 `2,550 / 24,772`, `R@10=0.1029388`; gate A `2,481` **PASS** by 69.
- vs #624 defective: `+63`; vs #501 Euclidean: `+99`; vs #612: `+39`; vs #579: `-60`; vs #604: `-61`.
- L2 first-loss `8,076`, below #624 `8,198` and #579 `8,019`-range; L1 `12,378` remains the cost.
- Stage4 `audit_20261204T110441Z` PASS; R2 `r2:genrec/327/`.

## Hypothesis outcome
- `H1` duplicate beta is the cause of the flattened kernel: **SUPPORTED** (kernel stats and +63 hits).
- `H2` repaired kernel clears gate A: **SUPPORTED** (2,550).
- `H3` repaired kernel beats unbounded #579: **REFUTED** (2,550 < 2,610).
