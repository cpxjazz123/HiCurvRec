# Issue #624 diagnosis (BoundedDualKernelRQ, graphwedge)

## Result
- Stage2 `final_collision=0.034066`; SID gate `allow=true` but quant_error `0.120` and effective_rank `10.29` are outside the diagnostic bands.
- Stage3 `2,487 / 24,772`, `R@10=0.1003956`; gate A `>=2,481` **PASS** by 6 hits.
- Stage4 `audit_20261204T103258Z` PASS; R2 `r2:genrec/326/`.
- L1 first-loss `12,104` (vs #622 `11,866`), L2 `8,198` (vs #622 `8,733`): the bounded floor does repair most of #622's L2 damage, but it also gives back L1 and full-SID hits.

## Root cause answer
The unbounded exponential decay was indeed responsible for the L2 cut in #622 (`8,733 -> 8,198`, `-535`). Bounding the decay at `1-beta` preserves graph connectivity and raises total hits above the Euclidean baseline (`2,487` vs `2,451`, `+36`). It does not recover the unbounded kernel's `#579` level (`2,610`): the L2 repair is offset by L1/full-SID losses, so bounded symmetry is only a marginal gain over Euclidean.

## Hypothesis outcome
- `H1` bounded decay repairs L2 relative to #622: **SUPPORTED** (`8,198 < 8,733`).
- `H2` gate A is cleared: **SUPPORTED** (2,487 >= 2,481).
- `H3` bounded kernel matches #579 quality: **REFUTED** (2,487 vs 2,610).
