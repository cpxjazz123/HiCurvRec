## Issue #607 result: gate A PASS, gate B FAIL

- Gate A `graphwedge`: `2,498 / 24,772` hits, `R@10=0.100840`, passes `>= 2,481`
  (below #579 `2,610` and #604 `2,611`).
- Gate B `graphm3`: `2,272 / 24,772` hits, `R@10=0.091716`, fails `>= 2,468`
  (-94 vs #579 graphm3 `2,366`).
- Strict separation implemented: `K_hyp` uses `d_-` only, `K_sph` uses `d_+`
  only, independent Q25/Q50 widths; `d_neg_sq_share=0.948555` on graphwedge.
- Stage2 SID gates passed: A collision `0.036888`, B `0.071961`.
- Stage4 A/B both PASS; R2 A `r2:genrec/307/`, B `r2:genrec/308/`.
- The pure kernel separation is theoretically cleaner but not a retrieval win;
  graphm3 remains failed.

Evidence: `results/research/issue607/`.
