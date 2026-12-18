# MotifGraphSID v76 Cross-Geometry Symmetric Hyperbolic Consistency Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,734 held-out training events (38 dropped); candidate table weight decay 0.1.
- v3-faithful dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).
- Existing v41 attention-weighted Euclidean reverse-consensus term (`1.0 * L_attn-rev`) is retained unchanged; its teacher is the detached attention-weighted probability mean of the three single-view softmax distributions in full-catalog Euclidean logit space.

## Mechanism Change (one hypothesis)

- Evaluate both ranking geometries on the same self-excluded valid prototype support $P$ (prototype items present in the candidate table; 9885 items in this build) for each batch anchor $i \in A$:
  $$l^{E}_{ij} = \langle z_i^{\text{fused}}, W_{c,j}\rangle, \qquad
    l^{H}_{ij} = -d_H\!\left(z_i^{\text{fused}}, \operatorname{sg}(z_j^{\text{fused}})\right),$$
  where $d_H$ is the stable c=1 Lorentz tangent-chart distance implemented by `hyperbolic_distance_tangent_matrix` (`exp_0` / `log_0`, curvature c=1), and the self position $j=i$ is masked to `NO_SELF_LOGIT=-1e9` in both logits. Prototype directions in $l^H$ are detached.
- Let $p^{E}_i=\operatorname{softmax}(l^{E}_i)$, $p^{H}_i=\operatorname{softmax}(l^{H}_i)$. Add the symmetric cross-geometry consistency term:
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

- Forward: `ViewFusion.forward_with_views` computes unit per-view projections and masked attention, producing unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `cross_geometry_symmetric_consistency_loss` computes the Euclidean table logits and Lorentz prototype logits on the same support and the two KL directions.
- Backward: in the first KL, the prototype teacher and all prototypes are detached, so gradients flow through the Euclidean student to fused anchor rows and candidate-table rows; in the second KL, the Euclidean teacher is detached and prototypes remain detached, so gradients flow only through fused anchor rows into their view projections/attention. Non-anchor fused rows receive zero cross-geometry gradient. The main Euclidean CE, stop-gradient Lorentz prototype CE, and v41 reverse-consensus loss retain their original gradients.
- Conservation/boundaries: both distributions are softmaxes over identical self-excluded support, so $L_{\text{cross}}\ge 0$ and vanishes iff the two geometries induce the same ranking distribution; teacher probabilities are detached in both directions. Hyperbolic geometry appears only in this motif-fusion next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3/v41 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation or test label is read by the target builder for training; the held-out validation split is used only for post-training diagnostic top-k reporting.

## Verification

- TDD tests written before implementation (`v76_tdd_red.txt`): (a) exact formula and stop-gradient boundary for `cross_geometry_symmetric_consistency_loss` (detached teachers/prototypes, anchor-only fused gradient, candidate-table gradient through the Euclidean student); (b) training loss decreases and reports `CROSS_GEOMETRY_SYMMETRIC_CONSENSUS_DUAL_GEOMETRY_MODEL`, cross-geometry flags, fixed weight 1.0, same support, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v76_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target sha256 `552a996deb1a59b0acacd1fa18f5069cccd829d351fb8bd2f38a59ab42409b0f`, digest `1d4867f20ca0e5dfd714aea8fd6ddf0edbd7e29806acd2d9acceb78a984555c8`; 24,734 training events, 9,913 full catalog / 9,885 valid prototypes (cross-geometry support 9,885), valid coverage 9,885/9,922; fusion loss 18.234954 -> 16.317779, training top10 `0.24654`, outer validation top10 `0.09746`; target unit rank `24.5852`, mean pairwise cos `0.03079`, norms in `[1-1.2e-7, 1+1.2e-7]`.
