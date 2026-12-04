## Issue #615 result: E5 gamma=1.00 PASSES gate A; H_asym supported

- `graphwedge`: `2,520 / 24,772` hits, `R@10=0.101728`.
- vs E1 (#579 gamma=0) `2,610`: -90 hits.
- Stage2 collision `0.040415`; Stage4 `audit_20261204T075024Z` PASS; R2 `r2:genrec/316/`.
- Enhancement kernel must remain on `D_+`; mixing `D_-` into it dilutes local
  cluster cohesion (H_asym supported, H_sym rejected).
- No graphm3 run (gamma inactive).

Evidence: `results/research/issue615/`.
