## Correction — the v11 graphm3 measurement used a permuted weight field

While implementing the curvature-adaptive kernel for #794 I found an implementation defect in the
v11 **graphm3** tree (`TIGER_2018_graphm3_geokernel_v11_rq`, locked in #791/#792):

- `GM3.triangle_adjacency` returns a CSR whose indices are **not sorted** (the wedge and square
  motifs are sorted). The v11 `weighted_adjacency` called `sort_indices()` on a copy *after* the
  block distances had been enumerated in the stored order and then multiplied `data` by those
  weights, so each weight was attached to a different column than the edge it was computed for.
- Evidence: canonicalised vs stored-order weighting of the same matrix differ only by entry
  order, yet feed different weight fields to the operator; the corrected stored-order build of
  the balanced kernel reproduces the v7 #761 target to Procrustes `1.2e-15`, while the sorted
  application gives `0.42`. Details and a regression test:
  `results/research/issue794/{DIAGNOSIS.md,VERDICT.md}` and
  `stage2_RQ-VAE/TIGER_2018_graphm3_geokernel_v12_rq/tests/test_geokernel_v12_m3.py`.

Consequence: the #792 result (`2,297` vs the `2,301.33` gate, R2 `r2:genrec/410/`) measured a
permuted v11-m3 kernel, not the intended one, so it is **not a valid test of the v11 graphm3
mechanism**. The graphwedge (#786) and graphm4 (#788) motifs are sorted and were unaffected. The
v12 candidate (#794, commit `5a0b67b0a`) uses the stored order and reproduces the v7 reference to
`1.2e-15`; a corrected v11-m3 or v12-m3 run needs a new authorization issue. This comment is a
record only; the issue stays closed.
