# MotifGraphSID v86 Confidence-Weighted Full-Catalog Attention Reverse Consensus Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 exact dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).

## Mechanism Change (one hypothesis)

- Keep the v41 full-catalog attention-weighted Euclidean reverse-consensus support and teacher form, but confidence-weight each anchor's KL using detached teacher entropy without any new tunable hyperparameter.
- For each batch anchor $i\in A$:
  - Detached teacher probability mean over views on the full catalog $C$:
    $$p_{i,v}=\operatorname{softmax}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_c)^\top\right),\qquad
      p_i=\sum_v \frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}\,p_{i,v}.$$
  - Detached teacher entropy and certainty weight:
    $$h_i=-\sum_{j=1}^{C}p_{ij}\log p_{ij},\qquad
      w_i=\operatorname{clamp}\!\left(1-\frac{h_i}{\log C},\,0,\,1\right).$$
    A uniform teacher has $w_i=0$; a sharper teacher approaches $w_i=1$.
  - Live fused Euclidean student over the same full catalog:
    $$q_i^{\mathrm{E}}=\operatorname{softmax}\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_c)^\top\right).$$
  - Confidence-weighted reverse-consensus loss:
    $$L_{\text{attn-rev}}^{\text{conf}}=
      \frac{\sum_{i\in A} w_i\,\operatorname{KL}(p_i\|q_i^{\mathrm{E}})}
      {\max\!\left(\sum_{i\in A} w_i,10^{-12}\right)},$$
    with a `1e-12` clamp only inside `log(p)` for numerical safety.
- Total ranking loss unchanged in form and total consistency weight:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{attn-rev}}^{\text{conf}}.$$
  No support change and no v82/v84 cross or support terms; fixed normalization $\log C$; no new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `confidence_weighted_attention_reverse_consensus_euclidean_consistency_loss` constructs the detached attention-weighted per-view teacher over the full catalog, computes the detached entropy certainty weights and evaluates the live fused Euclidean student log-softmax.
- Backward: teacher probabilities, view directions, attention weights, candidate-table probe and entropy certainty weights are detached; only live fused anchor rows in the student distribution receive consistency gradients. Candidate-table weights, view projections and attention weights receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient. Main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original gradients.
- Conservation/boundaries: teacher and student are probability distributions over the full catalog; each per-anchor KL is nonnegative and certainty weights lie in $[0,1]$ with at least one positive weight in normal training batches; the weighted mean is nonnegative. Hyperbolic geometry appears only in the stop-gradient Lorentz prototype next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation/test labels are used in training.

## Verification

- TDD tests written before implementation (`v86_tdd_red.txt`, 3 failed): (a) exact entropy-certainty weighted full-catalog attention KL formula and stop-gradient boundary for `confidence_weighted_attention_reverse_consensus_euclidean_consistency_loss` (detached teacher/weights/table, anchor-only fused gradient, zero candidate/view/attention grad); (b) training loss decreases and reports `CONFIDENCE_WEIGHTED_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, full-catalog space, attention-weighted probability-mean teacher, confidence weighting `entropy_certainty_1_minus_h_over_log_C`, `log_full_catalog_size`, `cross_geometry_consistency=False`, fixed consistency weight 1.0, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v86_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76-v85 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v86_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v86_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports confidence-weighted full-catalog attention reverse consensus over the same full catalog with detached teacher probabilities, view directions, attention weights, candidate-table probe and entropy weights, and no v82/v84 support/cross terms.
