# Issue #376 DIAGNOSIS

## Observed failure

R2 159 (`TIGER_2018_hop2diff_rq`, SID `8f66adfa...`) Stage3 beam trace on 24,772 rows:

| Correct-prefix first dropout | rows |
|---|---:|
| L1 | 4 |
| L2 | 13,789 |
| L3 | 7,856 |

Conditional survival L2/L3: 44.33% / 28.44%. Among L2/L3 first-drop rows, 4,303/2,255 have at least 20 strictly higher-scoring tokens under the correct parent prefix; 5,577/2,432 still have another SID sharing the correct parent prefix in the final top-10. The coarse layer uses only 23/256 codes. On this SID, the old global top-32 diffusion support has 9,071 anchors with at least two same-parent supports at L2 and 1,267 at L3 (out of 9,913 valid anchors).

The existing trace has no complete cross-parent cumulative scores, so the remaining rows cannot be classified causally from local rank alone. The diagnosis gives a direction, not a proven Recall mechanism.

## Candidate causes

| ID | Statement | Status |
|---|---|---|
| H1 | After L1 becomes nearly free, fine-layer (L2/L3) ranking is the dominant recall bottleneck. | SUPPORTED (observation) |
| H2 | The existing diffusion target is global: it dilutes the same-parent neighbours that actually compete at L2/L3. Prefix-conditioned support is required. | UNTESTED |
| H3 | Directly supervising the fine-layer soft code distribution can move L2/L3 ranks without touching the public hard assignment/Sinkhorn. | UNTESTED |
| H0 | The L2/L3 losses are irreducible beam/score artefacts and no fine-layer training signal can raise full recall. | UNTESTED (null) |
| H4 | Prefix filtering shrinks support too far (L3 has only 1,267 usable anchors), so the term is too sparse to matter or overfits. | UNTESTED (risk) |

## Low-cost checks before training

1. Graph and full-support table SHA against the frozen transition graph.
2. Same-parent mask applied before top-32; row sums 1; fewer-than-two support rows skipped.
3. L2 term gradients: encoder + L2 codebook, zero on L1 and L3; L3: encoder + L3 codebook, zero on L1/L2.
4. Auxiliary-off public forward/export itemwise unchanged.
5. Full-support coverage counts and per-level codebook usage recorded.

## Six admission questions

1. Problem: after L1 is nearly free, L2/L3 first dropout (13,789/7,856) dominates.
2. Evidence: R2 159 trace, conditional survival 44.33%/28.44%, and same-parent higher-scoring tokens.
3. Mechanism: prefix-filtered diffusion support + fine-layer soft-code KL changes the ranking signal at the layer where the loss happens.
4. Difference vs #369: #369 supervised only L1 on global support; this term removes that L1 term and supervises L2/L3 after filtering the full support by the current hard parent prefix.
5. Metric: Stage3 `test_R@10` vs base 0.084491 and beh 0.103585; L2/L3 conditional retention; Stage2 collision <0.40; per-level codebook occupancy.
6. If it fails: we learn whether prefix-conditioned fine-layer supervision moves L2/L3 at all (gradient/occupancy evidence) and whether the support is too sparse (H4) or the bottleneck is elsewhere (H0).
