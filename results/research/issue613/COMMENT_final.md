## Issue #613 result: R6 alpha=2.00 FAILS gate A; H2 supported

- `graphwedge`: `2,418 / 24,772` hits, `R@10=0.097610`.
- vs R4 (0.75) `2,511`: -93; vs R5 (1.00) `2,610`: -192; vs R1 (0.00) `2,498`: -80.
- Positive-subspace energy share rises to `9.79%`, but performance falls below R1:
  the R5 peak requires the exact full product geodesic (alpha=1), not a fixed
  positive-subspace energy threshold.
- Stage2 collision `0.039811`; Stage4 `audit_20261204T072712Z` PASS; R2 `r2:genrec/315/`.
- No graphm3 run (alpha inactive).

Evidence: `results/research/issue613/`.
