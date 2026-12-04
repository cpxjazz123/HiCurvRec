## Issue #619 result: CurvMag PASSES gate A but is slightly negative vs #579

- `graphwedge`: `2,602 / 24,772` hits, `R@10=0.105038`.
- vs #579 unweighted `2,610`: -8 hits (-0.032 pp); vs #604: -9.
- Block weights `[1.3187, 1.6222, 1.6609, 1.6451]`; positive-subspace share
  rises only mildly and does not improve the natural full product metric.
- Stage2 collision `0.037996`; Stage4 `audit_20261204T085905Z` PASS; R2 `r2:genrec/321/`.

Evidence: `results/research/issue619/`.
