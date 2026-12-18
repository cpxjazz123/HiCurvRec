# MotifGraphSID v77 One-Way Lorentz-to-Euclidean Hyperbolic Consistency Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,734 held-out training events (38 dropped); candidate table weight decay 0.1.
- v3-faithful dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).
- v41 attention-weighted Euclidean reverse-consensus term (`1.0 * L_attn-rev`) retained unchanged; its teacher is the detached attention-weighted probability mean of the three single-view softmax distributions in full-catalog Euclidean logit space.

## Mechanism Change (one hypothesis)

- Evaluate both ranking geometries on the same self-excluded valid prototype support $P$ (9885 items in this build) for each batch anchor $i \in A$:
  $$l^{E}_{ij} = \langle z_i^{\text{fused}}, W_{c,j}\rangle, \qquad
    l^{H}_{ij} = -d_H\!\left(z_i^{\text{fused}}, \operatorname{sg}(z_j^{\text{fused}})\right),$$
  where $d_H$ is the stable c=1 Lorentz tangent-chart distance implemented by `hyperbolic_distance_tangent_matrix` (`exp_0` / `log_0`, curvature c=1), and the self position $j=i$ is masked to `NO_SELF_LOGIT=-1e9` in both logits. Prototype directions in $l^H$ are detached.
- Let $p^{E}_i=\operatorname{softmax}(l^{E}_i)$, $p^{H}_i=\operatorname{softmax}(l^{H}_i)$. Replace v76's symmetric KL with the one-way detached Lorentz-to-Euclidean teacher consistency:
  $$L_{\text{cross}} = \frac{1}{|A|}\sum_{i\in A}
    \operatorname{KL}\!\left(\operatorname{sg}(p^{H}_i)\,\|\,p^{E}_i\right),$$
  with a `1e-12` clamp only inside `log(p)` for numerical safety.
- Total ranking loss:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid}} +
    \mathcal L_{\text{CE,prototype}} +
    1.0\,\mathcal L_{\text{attn-rev}} +
    1.0\,\mathcal L_{\text{cross}}.$$
  The cross-geometry weight reuses the existing fixed unit reverse-consensus weight. No new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views` computes unit per-view projections and masked attention, producing unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `cross_geometry_lorentz_to_euclidean_consistency_loss` computes the Euclidean table logits and one-way KL on the shared support. In the trainer, the already-computed stop-gradient Lorentz `p_logits` is passed as the teacher tensor (only when the prototype-table support is the full prototype catalog, which holds for the 9885-item support); the teacher is immediately detached, so this reuse is mathematically identical to recomputing the same logits and avoids duplicate c=1 distance work.
- Backward: because the Lorentz teacher probabilities and all prototypes are detached, only the Euclidean student branch receives consistency gradients: gradients flow to fused anchor rows and candidate-table rows. Non-anchor fused rows receive zero cross-geometry gradient. The main Euclidean CE, stop-gradient Lorentz prototype CE, and v41 reverse-consensus loss retain their original gradients (the prototype CE still trains anchors through Lorentz logits; v76's reverse Euclidean-to-Lorentz consistency gradient is removed).
- Conservation/boundaries: both distributions are softmaxes over identical self-excluded support, so $L_{\text{cross}}\ge 0$ and vanishes iff the Euclidean student ranking distribution equals the detached Lorentz prototype teacher distribution; the teacher is detached and fixed for each step. Hyperbolic geometry appears only in this motif-fusion next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3/v41 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation or test label is read by the target builder for training; the held-out validation split is used only for post-training diagnostic top-k reporting.

## Verification

- TDD tests written before implementation (`v77_tdd_red.txt`, 3 failed): (a) exact one-way formula and stop-gradient boundary for `cross_geometry_lorentz_to_euclidean_consistency_loss` (detached teacher/prototypes, anchor-only fused gradient, candidate-table gradient through the Euclidean student); (b) training loss decreases and reports `LORENTZ_TO_EUCLIDEAN_CONSENSUS_DUAL_GEOMETRY_MODEL`, `cross_geometry_consistency_symmetric=False`, direction `prototype_lorentz_to_table_euclid`, fixed weight 1.0, same support, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v77_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target sha256 `30a85f8bedac3999cf14b69261b42f842fedce692bbae1086f9a6e5aa206a3bd`, digest `340ea139396d6cf5fe4d0ac469262d1dd725a8d03d192d4a6af29e01229a8d45`; 24,734 training events, 9,913 full catalog / 9,885 valid prototypes (cross-geometry support 9,885), valid coverage 9,885/9,922; fusion loss 18.234906 -> 16.200623, training top10 `0.24404`, outer validation top10 `0.09779`; target unit rank `26.0952`, mean pairwise cos `0.03225`, norms in `[1-1.2e-7, 1+1.2e-7]`; trainer reused the stop-gradient Lorentz prototype logits (`cross_geometry_reused_prototype_logits=true`).
