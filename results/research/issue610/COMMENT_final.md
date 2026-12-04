## Issue #610 result: R3 alpha=0.50 PASSES gate A

- `graphwedge`: `2,509 / 24,772` hits, `R@10=0.101284`.
- vs R1 (#607 alpha=0) `2,498`: +11 hits (+0.044 pp).
- vs R5 (#579 alpha=1) `2,610`: -101 hits (-0.408 pp).
- Stage2 collision `0.037190`; SID gate passed.
- Stage4 `audit_20261204T063450Z` PASS; R2 `r2:genrec/312/`.
- The alpha response is monotone on the two anchors (`2498 -> 2509 -> 2610`):
  the midpoint is valid but not an interior optimum. No graphm3 run (all
  positive curvature => alpha inactive).

Evidence: `results/research/issue610/`.
