## Issue #606 result: gate A PASS, gate B FAIL

- Gate A `graphwedge`: `2,528 / 24,772` hits, `R@10=0.102051`, passes `>= 2,481`
  (below #604 `2,611` and #579 `2,610`).
- Gate B `graphm3`: `2,316 / 24,772` hits, `R@10=0.093493`, fails `>= 2,468`
  (-32 vs #604 `2,348`).
- Stage2 SID gates passed: A collision `0.035477`, B `0.077404`.
- Stage4 A/B both PASS / `archive_ready=true`; R2 A `r2:genrec/304/`, B `r2:genrec/305/`.
- The full-32 orthogonal complement and post-750 injection do not rescue the
  graphm3 L2/L3 bottleneck; no ablation or seed was run.

Evidence: `results/research/issue606/`.
