## Issue #612 result: R4 alpha=0.75 PASSES gate A; Branch C

- `graphwedge`: `2,511 / 24,772` hits, `R@10=0.101364`.
- vs R3 (`alpha=0.50`) `2,509`: +2 hits.
- vs R1 (`alpha=0`) `2,498`: +13.
- vs R5 (`alpha=1`) `2,610`: -99.
- Stage2 collision `0.039508`; Stage4 `audit_20261204T070116Z` PASS; R2 `r2:genrec/313/`.
- Branch C: the main gain is concentrated in `(0.75, 1.00]`; alpha is flat
  from 0.5 to 0.75 and jumps at the full mixed distance.
- No graphm3 run (alpha mathematically inactive).

Evidence: `results/research/issue612/`.
