## Issue #604 result: gate A PASS, gate B FAIL

- Candidate `OrthoGeoSpecRQ` runs both motifs with frozen `VQLayer`/RQ-VAE and
  two live heads on the same STE `quantized` vector.
- Gate A `graphwedge`: `2,611 / 24,772` hits, `R@10=0.105401`, passes `>= 2,481`
  (+1 vs #579 `2,610`).
- Gate B `graphm3`: `2,348 / 24,772` hits, `R@10=0.094784`, fails `>= 2,468`
  (-18 vs #579 graphm3 `2,366`, -120 vs #488 `2,468`).
- Stage2 SID gates passed: A collision `0.038097`; B `0.065813`.
- Stage4 audits PASS / `archive_ready=true`; R2 A `r2:genrec/301/`, B `r2:genrec/303/`.
- The orthogonal complement is not enough for the graphm3 L3 bottleneck; the
  next mechanism should target L3 partition directly.

Evidence: `results/research/issue604/`.
