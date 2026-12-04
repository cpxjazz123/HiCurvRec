## Issue #609 result: gate A PASS, gate B FAIL

- Gate A `graphwedge`: `2,490 / 24,772` hits, `R@10=0.100517`, passes `>= 2,481`
  (below #604 `2,611` and #579 `2,610`).
- Gate B `graphm3`: `2,166 / 24,772` hits, `R@10=0.087437`, fails `>= 2,468`
  (-450 vs #604).
- The scale-invariant Thomson codebook potential is implemented and
  gradient-isolated; it improves graphm3 L1 first loss to `10,616` but pushes
  L2 to `9,460` and L3 to `1,681`.
- Stage2 SID gates pass: A collision `0.040415`, B `0.109655`.
- Stage4 A/B both PASS; R2 A `r2:genrec/309/`, B `r2:genrec/310/`.
- No ablation or seed was run.

Evidence: `results/research/issue609/`.
