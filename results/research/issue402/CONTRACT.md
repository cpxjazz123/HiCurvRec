# Issue #402 contract

- Base: `stage2_RQ-VAE/baseline/TIGER_2018_graphcoord_rq`, file-by-file copy.
- Target: original GraphCoord 32-d target and single linear readout.
- Weight: `w_i = 1 - 0.2 tanh(c_i)` from the #400-verified degree-corrected mean curvature;
  normalise by the mean over rows valid in both curvature and coordinate targets.
  Missing curvature on coordinate-valid non-isolated rows uses weight 1 and is counted.
- Unchanged: Euclidean Huber, ramp, 0.02 cap, public hard quantization/Sinkhorn/SID, Stage3,
  global batch 4096, four cards, KMeans random_state=42. No curvature prediction head.
- Falsifiable: if the L1 association is actionable, Stage3 R@10 exceeds GraphCoord 0.102939;
  otherwise H1 is refuted for this weight map.
- Evidence: constant-weight equivalence, low-curvature gradient, weight range/mean, four-rank smoke,
  head reload audit, Stage2 metrics, R2 archive.
