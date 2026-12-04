# Issue #622 diagnosis (SynergyDualKernelRQ on graphm3)

## Result
- Stage2 `final_collision=0.075993`; SID gate `allow=true` (collision 0.0757, quant_error 0.0596, effective_rank 4.27).
- Stage3 `2,257 / 24,772` hits, `R@10=0.0911109`.
- Gate B (>=2,468) **FAIL**; vs #488 graphm3 `-211`; vs #579 graphm3 trace `-109`.
- L2 first-loss `8,733` (vs #579 `8,700`-range): the new gate did not repair L2 overlap.
- Stage4 `audit_20261204T095124Z` PASS; R2 `r2:genrec/324/`.

## Root cause
The geometric claim held numerically: on graphm3 `beta_decay=0.1904495`, `beta_plus=0.0952248`, so the decay kernel is no longer identically 1.0. But activating it at this amplitude reduces hits relative to both the Euclidean graphm3 baseline and the single-sphere variant. Full-dual synergy transfers only in `graphwedge`; graphm3's all-positive curvature regime is not repaired by re-enabling the decay kernel.

## Hypothesis outcome
- `H1` decay gate activates on graphm3: **SUPPORTED** (beta_decay 0.19045).
- `H2` activation repairs gate B: **REFUTED** (2,257 < 2,468).
- `H3` graphwedge equivalence is bit-identical: **SUPPORTED** by unit assertion.
