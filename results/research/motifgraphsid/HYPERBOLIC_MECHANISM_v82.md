# MotifGraphSID v82 v3-Base Reverse Detached-Table Consistency Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 exact dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).
- **No v41 attention-weighted Euclidean reverse-consensus term**: the v3 base contains only the two CE terms plus the single reverse detached-table consistency below. This is a new mechanism defined directly on v3 base, not an ablation switch.

## Mechanism Change (one hypothesis)

- On the same self-excluded valid prototype support $P$ (9885 items in this build), for each batch anchor $i \in A$:
  - Detached Euclidean teacher from live-anchor detached fused directions and detached candidate-table probe rows $W_c^{\mathrm{det}}= \operatorname{sg}(W_c[P])$:
    $$l^{E}_{ij}=\langle\operatorname{sg}(z_i^{\mathrm{fused}}),\operatorname{sg}(W_{c,j})\rangle,\qquad p_i^{E}=\operatorname{softmax}(l_i^{E}\text{ with }j=i\text{ masked to }-10^9).$$
  - Live Lorentz student from live fused anchors against detached fused prototype directions:
    $$l^{H}_{ij}=-d_H\!\left(z_i^{\mathrm{fused}},\operatorname{sg}(z_j^{\mathrm{fused}})\right),\qquad p_i^{H}=\operatorname{softmax}(l_i^{H}\text{ with }j=i\text{ masked to }-10^9).$$
    Here $d_H$ is the stable $c=1$ Lorentz tangent-chart distance implemented by `hyperbolic_distance_tangent_matrix` (`exp_0` / `log_0`, curvature $c=1$).
- Reverse one-way consistency:
  $$L_{\text{cross}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{E})\,\|\,p_i^{H}\right),$$
  with a `1e-12` clamp only inside `log(p)` for numerical safety.
- Total ranking loss:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid}} +
    \mathcal L_{\text{CE,prototype}} +
    1.0\,\mathcal L_{\text{cross}}.$$
  The cross-geometry weight reuses the existing fixed unit reverse-consensus weight. No v41 attention-consensus term, no new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views` computes unit per-view projections and masked attention, producing unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `v3_reverse_detached_table_euclidean_to_lorentz_consistency_loss` computes the detached-table Euclidean teacher and live-anchor Lorentz student. In the trainer, the already-computed stop-gradient Lorentz `p_logits` is passed as the live Lorentz student logits (only when the prototype-table support is the full prototype catalog, which holds for the 9885-item support); this reuse is mathematically identical to recomputing it and preserves the live anchor path.
- Backward: the teacher detaches fused anchors, candidate-table probe and teacher probabilities; the Lorentz student detaches prototypes. Therefore consistency gradients reach only live fused anchor rows through the live Lorentz prototype branch; candidate-table weights receive zero cross-consistency gradient. The main Euclidean CE and stop-gradient Lorentz prototype CE retain their original gradients; candidate-table rows are trained by Euclidean CE and original weight decay only. There is no attention-consensus gradient path.
- Conservation/boundaries: both teacher and student distributions are softmaxes over identical self-excluded support, so $L_{\text{cross}}\ge 0$ and vanishes iff the live Lorentz student distribution matches the detached Euclidean teacher; the live fused anchors still depend on fusion parameters, giving non-zero anchor gradients. Hyperbolic geometry appears only in this motif-fusion next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation/test labels are used in training.

## Verification

- TDD tests written before implementation (`v82_tdd_red.txt`, 3 failed): (a) exact reverse detached-table KL formula and stop-gradient boundary for `v3_reverse_detached_table_euclidean_to_lorentz_consistency_loss` (detached teacher/probe/prototypes, anchor-only fused gradient, zero candidate-table grad); (b) training loss decreases and reports `V3_REVERSE_DETACHED_TABLE_EUCLIDEAN_TO_LORENTZ_CONSISTENCY_MODEL`, direction `detached_table_euclid_to_prototype_lorentz`, `reverse_consensus_consistency=False`, `attention_weighted_reverse_consensus_consistency_dual_geometry=False`, `v3_base_without_attention_reverse_consensus=True`, fixed cross weight 1.0, same self-excluded support, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v82_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76/v77/v78/v79/v80/v81 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v82_hyperbolic.npz`; sha256 `14e04e6bd62aa488636f420798bfb7cd298ccf5509deff347d6ef375a6271a1d`, digest `db27b0d68c5bc011073681bb7aee23d92a2b00b0a44ff1c49df4f5e1f03773a0`, bound in `motifgraphsid.py` after the frozen build.
- 24,734 training events (38 dropped), 9,913 full catalog / 9,885 valid prototypes (cross-geometry support 9,885), valid coverage 9,885/9,922; fusion loss `18.235006 -> 16.777055`, training top10 `0.17389`, outer validation top10 `0.100174`; target effective rank `15.0289`, mean pairwise cos `0.13481`, norms within `[1-1.2e-7, 1+1.2e-7]`; trainer reports `reverse_consensus_consistency=False`, `v3_base_without_attention_reverse_consensus=True`, reuses stop-gradient Lorentz prototype logits as live student (`cross_geometry_reused_prototype_logits=true`) and detaches candidate-table probe, teacher distributions and prototypes (`cross_geometry_*_detached=true`).
