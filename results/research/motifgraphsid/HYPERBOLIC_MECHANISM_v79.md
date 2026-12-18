# MotifGraphSID v79 Reverse Detached-Table Euclidean-to-Lorentz Consistency Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,734 held-out training events (38 dropped); candidate table weight decay 0.1.
- v3-faithful dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).
- v41 attention-weighted Euclidean reverse-consensus term (`1.0 * L_attn-rev`) retained unchanged; its teacher is the detached attention-weighted probability mean of the three single-view softmax distributions in full-catalog Euclidean logit space.

## Mechanism Change (one hypothesis)

- Evaluate both ranking geometries on the same self-excluded valid prototype support $P$ (9885 items in this build) for each batch anchor $i \in A$:
  $$l^{E}_{ij} = \langle \operatorname{sg}(z_i^{\text{fused}}), \operatorname{sg}(W_{c,j})\rangle, \qquad
    l^{H}_{ij} = -d_H\!\left(z_i^{\text{fused}}, \operatorname{sg}(z_j^{\text{fused}})\right),$$
  where $d_H$ is the stable c=1 Lorentz tangent-chart distance implemented by `hyperbolic_distance_tangent_matrix` (`exp_0` / `log_0`, curvature c=1), and the self position $j=i$ is masked to `NO_SELF_LOGIT=-1e9` in both logits. The Euclidean teacher uses detached fused anchors and detached candidate-table probe rows; the Lorentz student uses live fused anchors against detached prototypes.
- Let $p^{E}_i=\operatorname{softmax}(l^{E}_i)$, $p^{H}_i=\operatorname{softmax}(l^{H}_i)$. Replace v78's Lorentz-to-Euclidean term with the reverse one-way detached-table Euclidean-to-Lorentz consistency:
  $$L_{\text{cross}} = \frac{1}{|A|}\sum_{i\in A}
    \operatorname{KL}\!\left(\operatorname{sg}(p^{E}_i)\,\|\,p^{H}_i\right),$$
  with a `1e-12` clamp only inside `log(p)` for numerical safety.
- Total ranking loss:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid}} +
    \mathcal L_{\text{CE,prototype}} +
    1.0\,\mathcal L_{\text{attn-rev}} +
    1.0\,\mathcal L_{\text{cross}}.$$
  The cross-geometry weight reuses the existing fixed unit reverse-consensus weight. No new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views` computes unit per-view projections and masked attention, producing unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `cross_geometry_detached_euclidean_to_lorentz_consistency_loss` computes detached-table Euclidean teacher logits under `torch.no_grad()` using `z_anchor.detach()` and `W_c.detach()`, then computes live Lorentz prototype student logits using live anchors against detached prototypes and the reverse KL. In the trainer, the already-computed stop-gradient Lorentz `p_logits` is passed as the live Lorentz student logits (only when the prototype-table support is the full prototype catalog, which holds for the 9885-item support); this reuse is mathematically identical to recomputing the same logits and avoids duplicate c=1 distance work.
- Backward: Euclidean teacher probabilities and the candidate-table probe are detached; Lorentz prototypes are detached. Therefore gradients from $L_{\text{cross}}$ reach only live fused anchor rows through the Lorentz student logits (and through them the anchor-row projections/attention); non-anchor fused rows receive zero cross-geometry gradient, and candidate-table weights receive zero cross-consistency gradient. The main Euclidean CE, stop-gradient Lorentz prototype CE, and v41 reverse-consensus loss retain their original gradients; candidate-table rows are trained by Euclidean CE and their original weight decay only.
- Conservation/boundaries: both distributions are softmaxes over identical self-excluded support, so $L_{\text{cross}}\ge 0$ and vanishes iff the live Lorentz student ranking equals the detached-table Euclidean teacher; the student still depends on the live fused anchor direction, giving a non-zero anchor gradient. Hyperbolic geometry appears only in this motif-fusion next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3/v41 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation or test label is read by the target builder for training; the held-out validation split is used only for post-training diagnostic top-k reporting.

## Verification

- TDD tests written before implementation (`v79_tdd_red.txt`, 3 failed): (a) exact reverse one-way formula and stop-gradient boundary for `cross_geometry_detached_euclidean_to_lorentz_consistency_loss` (detached Euclidean teacher/table/prototypes, anchor-only fused gradient, zero candidate-table grad); (b) training loss decreases and reports `DETACHED_TABLE_EUCLIDEAN_TO_LORENTZ_CONSENSUS_DUAL_GEOMETRY_MODEL`, `cross_geometry_consistency_symmetric=False`, direction `detached_table_euclid_to_prototype_lorentz`, `cross_geometry_table_detached=True`, fixed weight 1.0, same support, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v79_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76/v77/v78 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target sha256 `038909475f24ba9ef55fecdbab9753c9df74b120885065fd8efdad97bf763ed3`, digest `8faf095c0893c351a5c93d21f03671d0d32356477f7ec45b6eefb0b5a0fed7e0`; 24,734 training events, 9,913 full catalog / 9,885 valid prototypes (cross-geometry support 9,885), valid coverage 9,885/9,922; fusion loss 18.235025 -> 16.613476, training top10 `0.22989`, outer validation top10 `0.09746`; target unit rank `22.5499`, mean pairwise cos `0.03957`, norms in `[1-1.2e-7, 1+1.2e-7]`; trainer reused stop-gradient Lorentz prototype logits as live student (`cross_geometry_reused_prototype_logits=true`) and detached the Euclidean candidate-table probe (`cross_geometry_table_detached=true`).
