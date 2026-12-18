# MotifGraphSID v80 Detached-Table Symmetric Bidirectional Consistency Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,734 held-out training events (38 dropped); candidate table weight decay 0.1.
- v3-faithful dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).
- v41 attention-weighted Euclidean reverse-consensus term (`1.0 * L_attn-rev`) retained unchanged; its teacher is the detached attention-weighted probability mean of the three single-view softmax distributions in full-catalog Euclidean logit space.

## Mechanism Change (one hypothesis)

- Evaluate both ranking geometries on the same self-excluded valid prototype support $P$ (9885 items in this build) for each batch anchor $i \in A$:
  $$l^{E}_{ij} = \langle z_i^{\text{fused}}, \operatorname{sg}(W_{c,j})\rangle, \qquad
    l^{H}_{ij} = -d_H\!\left(z_i^{\text{fused}}, \operatorname{sg}(z_j^{\text{fused}})\right),$$
  where $d_H$ is the stable c=1 Lorentz tangent-chart distance implemented by `hyperbolic_distance_tangent_matrix` (`exp_0` / `log_0`, curvature c=1), and the self position $j=i$ is masked to `NO_SELF_LOGIT=-1e9` in both logits. The Euclidean candidate-table probe rows are detached in both branches; Lorentz prototype directions are detached.
- Let $p^{E}_i=\operatorname{softmax}(l^{E}_i)$, $p^{H}_i=\operatorname{softmax}(l^{H}_i)$. Combine v78's forward and v79's reverse detached-table directions into a symmetric bidirectional consistency term:
  $$L_{\text{cross}} = \frac{1}{2|A|}\sum_{i\in A}\left[
    \operatorname{KL}\!\left(\operatorname{sg}(p^{H}_i)\,\|\,p^{E}_i\right)
    + \operatorname{KL}\!\left(\operatorname{sg}(p^{E}_i)\,\|\,p^{H}_i\right)\right],$$
  with a `1e-12` clamp only inside `log(p)` for numerical safety.
- Total ranking loss:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid}} +
    \mathcal L_{\text{CE,prototype}} +
    1.0\,\mathcal L_{\text{attn-rev}} +
    1.0\,\mathcal L_{\text{cross}}.$$
  The cross-geometry weight reuses the existing fixed unit reverse-consensus weight; the $1/2$ is the fixed symmetric-average coefficient. No new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views` computes unit per-view projections and masked attention, producing unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `cross_geometry_detached_table_symmetric_consistency_loss` computes live-anchor Euclidean table logits against detached candidate-table probe rows and live-anchor Lorentz logits against detached prototypes, then computes the two KL directions on the same self-excluded support. In the trainer, the already-computed stop-gradient Lorentz `p_logits` is passed as the live Lorentz student logits (only when the prototype-table support is the full prototype catalog, which holds for the 9885-item support); this reuse is mathematically identical to recomputing the same logits and avoids duplicate c=1 distance work.
- Backward: each KL direction detaches its teacher distribution; the candidate-table probe and Lorentz prototypes are detached. Therefore the first KL updates live fused anchor rows through the Euclidean student distribution, the second KL updates live fused anchor rows through the Lorentz student distribution, and non-anchor fused rows receive zero cross-geometry gradient. Candidate-table weights receive zero cross-consistency gradient from both directions. The main Euclidean CE, stop-gradient Lorentz prototype CE, and v41 reverse-consensus loss retain their original gradients; candidate-table rows are trained by Euclidean CE and original weight decay only.
- Conservation/boundaries: both distributions are softmaxes over identical self-excluded support, so $L_{\text{cross}}\ge 0$ and vanishes iff the live Euclidean (detached-table) and Lorentz (detached-prototype) student distributions match their detached bidirectional teachers; both students still depend on live fused anchor directions, giving non-zero anchor gradients. Hyperbolic geometry appears only in this motif-fusion next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3/v41 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation or test label is read by the target builder for training; the held-out validation split is used only for post-training diagnostic top-k reporting.

## Verification

- TDD tests written before implementation (`v80_tdd_red.txt`, 3 failed): (a) exact symmetric bidirectional formula and stop-gradient boundary for `cross_geometry_detached_table_symmetric_consistency_loss` (detached teacher distributions/candidate-table probe/prototypes, anchor-only fused gradient, zero candidate-table grad); (b) training loss decreases and reports `DETACHED_TABLE_SYMMETRIC_CONSISTENCY_DUAL_GEOMETRY_MODEL`, `cross_geometry_consistency_symmetric=True`, direction `detached_table_symmetric_bidirectional`, `cross_geometry_table_detached=True`, fixed weight 1.0, same support, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v80_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76/v77/v78/v79 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target sha256 `c84fde940a57f8e02b130ada1793975722582dd338b3d3f452cbf898f34e3a9d`, digest `86f2bdba8968f3e015bf483a700a74c4f1c5437f4ae80035b13a29f4284e465b`; 24,734 training events, 9,913 full catalog / 9,885 valid prototypes (cross-geometry support 9,885), valid coverage 9,885/9,922; fusion loss 18.235077 -> 16.375411, training top10 `0.27739`, outer validation top10 `0.09370`; target unit rank `25.4770`, mean pairwise cos `0.02514`, norms in `[1-1.2e-7, 1+1.2e-7]`; trainer reused stop-gradient Lorentz prototype logits as live student (`cross_geometry_reused_prototype_logits=true`) and detached the candidate-table probe in both directions (`cross_geometry_table_detached=true`).
