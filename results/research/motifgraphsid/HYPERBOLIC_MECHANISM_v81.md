# MotifGraphSID v81 Detached-Table Fused + Attention-View Mixture Consistency Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3-faithful dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).
- v41 attention-weighted Euclidean reverse-consensus term (`1.0 * L_attn-rev`) retained unchanged; its teacher is the detached attention-weighted probability mean of the three single-view softmax distributions in full-catalog Euclidean logit space.

## Mechanism Change (one hypothesis)

- Evaluate rankings on the same self-excluded valid prototype support $P$ (9885 items in this build) for each batch anchor $i \in A$. Let the detached candidate-table probe be $W^{\mathrm{det}} = \operatorname{sg}(W_c[P])$ and the origin-tangent Lorentz prototype directions be $\operatorname{sg}(z_j^{\mathrm{fused}})$ for $j \in P$.
- Define the detached fused-anchor Euclidean distribution over $P$:
  $$p_i^{\mathrm{fused}} = \operatorname{softmax}\!\left(
    \operatorname{sg}(z_i^{\mathrm{fused}}) (W^{\mathrm{det}})^\top
    \text{ with } j=i \text{ masked to } -10^9\right).$$
- Define the detached attention-weighted per-view Euclidean distribution over $P$. For each view $v$, let
  $$p_{i,v}^{\mathrm{view}} = \operatorname{softmax}\!\left(
    \operatorname{sg}(z_{i,v}^{\mathrm{dir}}) (W^{\mathrm{det}})^\top
    \text{ with } j=i \text{ masked to } -10^9\right),$$
  and aggregate with the normalized detached ViewFusion attention weights $\operatorname{sg}(a_{i,v})$:
  $$p_i^{\mathrm{views}} = \sum_v \frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}\,p_{i,v}^{\mathrm{view}}.$$
- The detached Euclidean teacher is the fixed equal probability mixture
  $$p_i^{E,\mathrm{mix}} = \frac{1}{2}\left(p_i^{\mathrm{fused}} + p_i^{\mathrm{views}}\right).$$
- The live Lorentz student is the self-excluded prototype distance softmax using live fused anchors against detached prototypes:
  $$l^{H}_{ij} = -d_H\!\left(z_i^{\mathrm{fused}}, \operatorname{sg}(z_j^{\mathrm{fused}})\right), \qquad
    p_i^{H} = \operatorname{softmax}(l_i^{H}).$$
  Here $d_H$ is the stable $c=1$ Lorentz tangent-chart distance implemented by `hyperbolic_distance_tangent_matrix` (`exp_0` / `log_0`, curvature $c=1$).
- Cross-geometry term (reverse one-way detached teacher to Lorentz student):
  $$L_{\text{cross}} = \frac{1}{|A|}\sum_{i\in A}
    \operatorname{KL}\!\left(\operatorname{sg}(p_i^{E,\mathrm{mix}})\,\|\,p_i^{H}\right),$$
  with a `1e-12` clamp only inside `log(p)` for numerical safety.
- Total ranking loss:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid}} +
    \mathcal L_{\text{CE,prototype}} +
    1.0\,\mathcal L_{\text{attn-rev}} +
    1.0\,\mathcal L_{\text{cross}}.$$
  The cross-geometry weight reuses the existing fixed unit reverse-consensus weight; the 1/2 mixture coefficients are fixed. No new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views` computes unit per-view projections and masked attention, producing unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `cross_geometry_detached_table_mixture_euclidean_to_lorentz_consistency_loss` computes the detached fused and attention-weighted per-view Euclidean teachers over the same self-excluded 9885 support, mixes them 0.5/0.5, and evaluates the live-anchor Lorentz student. In the trainer, the already-computed stop-gradient Lorentz `p_logits` is passed as the live Lorentz student logits (only when the prototype-table support is the full prototype catalog, which holds for the 9885-item support); this reuse is mathematically identical to recomputing it and preserves the live anchor path.
- Backward: the teacher mixture detaches fused anchors, per-view directions, attention weights, candidate-table probe and prototypes; the Lorentz student detaches prototypes. Therefore consistency gradients reach only live fused anchor rows through the live Lorentz prototype branch; candidate-table weights, view projections, and attention weights receive zero cross-consistency gradient. The main Euclidean CE, stop-gradient Lorentz prototype CE, and v41 reverse-consensus loss retain their original gradients; candidate-table rows are trained by Euclidean CE and original weight decay only.
- Conservation/boundaries: both teacher and student distributions are softmaxes over identical self-excluded support, so $L_{\text{cross}}\ge 0$ and vanishes iff the live Lorentz student distribution matches the detached mixture teacher; the live fused anchors still depend on fusion parameters, giving non-zero anchor gradients. Hyperbolic geometry appears only in this motif-fusion next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3/v41 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation/test labels are used in training.

## Verification

- TDD tests written before implementation (`v81_tdd_red.txt`, 3 failed): (a) exact fixed 0.5/0.5 mixture KL formula and stop-gradient boundary for `cross_geometry_detached_table_mixture_euclidean_to_lorentz_consistency_loss` (detached fused/attention-view teachers, candidate-table probe, prototypes, anchor-only fused gradient, zero candidate/view/attention grad); (b) training loss decreases and reports `DETACHED_TABLE_MIXTURE_EUCLIDEAN_TO_LORENTZ_CONSENSUS_DUAL_GEOMETRY_MODEL`, direction `detached_table_mixture_euclid_to_prototype_lorentz`, fixed mixture weights 0.5/0.5, same self-excluded support, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v81_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76/v77/v78/v79/v80 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v81_hyperbolic.npz`; sha256 `4fcb8c1e770f936a773e924090ebdf12f8df9e0fe8584c38b4def6ce405b7193`, digest `e69a2709dc38569084c3127b0d6e27d754b46d914733649e742e60cd83390cf7`, bound in `motifgraphsid.py` after the frozen build.
- 24,734 training events (38 dropped), 9,913 full catalog / 9,885 valid prototypes (cross-geometry support 9,885), valid coverage 9,885/9,922; fusion loss `18.235029 -> 16.220832`, training top10 `0.23676`, outer validation top10 `0.097666`; target effective rank `23.5082`, mean pairwise cos `0.03850`, norms within `[1-1.8e-7, 1+1.2e-7]`; trainer reuses stop-gradient Lorentz prototype logits as live student (`cross_geometry_reused_prototype_logits=true`) and detaches candidate-table probe, fused/view teacher directions, attention weights and prototypes (`cross_geometry_*_detached=true`).
