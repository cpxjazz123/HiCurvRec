# Issue #619 run log

## Implementation
- Start: #579 RicciSignedKernel v3; weight each block by `1 + abs(c_k)`.
- `D_curv = sqrt(sum w_k d_k^2)`; `D_+,curv = sqrt(sum_{c>0} w_k d_k^2)`.
- Target `results/research/issue619/wedge_curvmag_coords.npz`:
  `block_weights=[1.3187,1.6222,1.6609,1.6451]`,
  `kernel_weight_mean=0.674348`.
- Frozen model layers unchanged.

## Stage2/3/4/R2
- Stage2 `stage2_3fd7d88c3ab94197b74eaaac88da2d05`: collision `0.037996`.
- Stage3 `2,602 / 24,772`, `R@10=0.105038`.
- Stage4 `audit_20261204T085905Z` PASS; R2 `r2:genrec/321/`.
