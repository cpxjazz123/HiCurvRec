# Issue #627 diagnosis (BoundedDualKernelRQ v2 -> graphm3)

## Result
- Stage2 `final_collision=0.072364`; SID gate pass, no diagnostic warnings (quant_error 0.0606, effective_rank 4.15).
- Stage3 `2,370 / 24,772`, `R@10=0.0956725`; gate B `2,468` **FAIL** by 98.
- vs #488 Euclidean `-98`; vs #579 `+4`; vs #622 unbounded `+113`.
- L2 first-loss `8,735`, essentially #622's `8,733`: the bounded floor did not repair L2 on graphm3 despite `kernel_hyp_min=0.80968`.
- Stage4 `audit_20261204T113423Z` PASS; R2 `r2:genrec/329/`.

## Interpretation
The defect fix is real and improves graphm3 by 113 hits, but the bounded kernel hypothesis is refuted: preserving 81% of every edge weight does not restore the Euclidean baseline's L2 structure. L1 improves (`11,525` vs #488 `12,271`), L2 and full-SID degrade, so the kernel trades lower-level gains for mid-scale losses.

## Hypothesis outcome
- `H1` bounded floor prevents the #622 L2 cut: **REFUTED** (`8,735` vs `8,733`).
- `H2` bounded v2 clears gate B: **REFUTED** (2,370 < 2,468).
- `H3` defect fix alone improves graphm3: **SUPPORTED** (+113 vs #622).
