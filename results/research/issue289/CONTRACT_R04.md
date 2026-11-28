# Issue #289 — R04 contract

* Tree: `stage2_RQ-VAE/TIGER_l1_enc_bw_rq/` (R02's tree + the bucket-population group weights; R03 archived).
* The single main change: `pair_ranking_loss(..., weight)` — the per-group weighted mean
  `sum(w*hinge)/sum(w)`, with `w_g = mean(bucket_size[neg_d], bucket_size[neg_e])` from the current
  L1 partition (`bucket_sizes` over the catalogue, refreshed every 100 epochs).
* Preserved: the #274 curvature index, the L1 hinge, the per-module STE budgets (codebook 10 %,
  encoder 2 % of their own reconstruction gradients), margin 0.2, ramp 200, groups 64, protocol,
  seed 42, the 3000-epoch budget, no Stage3.
* Tests: the R01/R02 suite + `tests/test_bucket_weight.py` (the bucket count, the hand-computed
  weighted mean, the invalid weights); the mutation harness gains M12 (the weight silently ignored).
* Acceptance thresholds unchanged: P > 0.08097285816257246, N < 0.008752316503966327,
  C < 0.1511367795989751.
