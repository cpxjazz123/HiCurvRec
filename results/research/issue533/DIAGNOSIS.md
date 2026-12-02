# Issue #533 diagnosis — the readout was never wired, and the edge audit was frozen

## Audit finding (commit `a23fb50bad`)
Two implementation defects made the #532 run inadmissible:

1. **`CurvSpecHead.head` was never called.** `band_losses`/`alignment_loss` consumed the
   raw code vectors directly, bypassing the 32×32 linear readout. The head was built,
   added to the optimizer, and its rank diff was measured, but it received no gradient.
   The stage-2 symptoms match: `distinct_l2_prefixes` 5,167 (graphm3 5,671), `l3_collision`
   0.0932 (graphm3 0.0713), `prefix_entropy_bits[0]` 7.190 (graphm3 7.467),
   `occupancy` 230/256/256, `max_collision_bucket` 25.
2. **`edge_geodesic_sq` hardcoded c=0.** The audit always reported the Euclidean edge
   length `[1.0188, 0.1131, 0.1239, 0.0999]` and never the learned-curvature edge length
   or its ratio, so the curvature audit could not see the mechanism.

Neither defect is a mechanism failure; the mechanism contract was correct but unexecuted.

## Root-cause chain
`band_losses(codes, ...)` skipped `self.head(codes)` → codes were compared to the
motif SVD target in their own basis → the readout stayed at initialization and the
metric audit passed only because everything was Euclidean. The tests supplied fake
`prediction` tensors, so they never exercised the head either.

## Six pre-training questions
1. **Phenomenon:** the stage-2 prefix/collision metrics degrade exactly where the
   readout is bypassed.
2. **Most likely cause:** the missing head projection; the audit field is a separate
   reporting defect.
3. **Discriminating evidence:** after the fix, `head.head.weight/bias` gradients are
   non-zero, the head moves across the four ranks, and `c=0` matches
   `graph_coordinate_loss(head.head, codes, target)`.
4. **Causal path:** `head(codes)` maps the semantic code space into the band space;
   `phi`, the diameter-normalized geodesic, the edge curvature loss and the band
   weights are unchanged.
5. **Falsifiable prediction:** the fixed run reports both edge length² (c=0 and learned
   c) with a ratio different from 1; if it still finishes ≤2,468 hits, CurvSpecRQ is
   closed as a mechanism.
6. **Forbidden:** sweeps, seeds, ablations. One frozen run in a new tree.
