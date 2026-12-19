# MotifGraphSID v105 Equal-Budget Detached + Live Attention Teacher Reverse Consensus Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 exact dual-geometry next-item ranking base unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded). Hyperbolic geometry appears only in next-item ranking through the stop-gradient Lorentz prototype CE.

## Mechanism Change (one hypothesis)

- Keep v41 per-view detached full-catalog Euclidean probability-space teacher softmaxes and the v41 live fused-anchor full-catalog Euclidean candidate-table student unchanged. Combine two teacher distributions with an equal unit-budget split: the v41 **detached-attention teacher** (stable boundary, v41 geometry) and the v104 **live-attention teacher** (attention trainable through the teacher mixture), both scored against the same live student.
- Per-view detached probabilities over full catalog $C=9913$ (no self mask):
  $$p_{i,v}^{C}=\operatorname{softmax}_{j\in C}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_{c,j})^\top\right).$$
- Detached normalized attention weights and detached teacher:
  $$w_{i,v}^{\mathrm{det}}=\frac{\operatorname{sg}(a_{i,v})}{\max\!\left(\sum_{v'}\operatorname{sg}(a_{i,v'}),10^{-12}\right)},\qquad
    p_i^{C,\mathrm{det}}=\sum_v w_{i,v}^{\mathrm{det}}p_{i,v}^{C}.$$
- Live normalized attention weights and live teacher:
  $$w_{i,v}^{\mathrm{live}}=\frac{a_{i,v}}{\max\!\left(\sum_{v'}a_{i,v'},10^{-12}\right)},\qquad
    p_i^{C,\mathrm{live}}=\sum_v w_{i,v}^{\mathrm{live}}p_{i,v}^{C}.$$
- Unchanged v41 student over the same full catalog $C=9913$:
  $$q_i^{C}=\operatorname{softmax}_{j\in C}\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_{c,j})^\top\right).$$
- Equal unit-budget dual-teacher consistency objective:
  $$L_{\text{dual-attn-rev}}=\frac{1}{|A|}\sum_{i\in A}\left[
    \frac{1}{2}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{C,\mathrm{det}})\,\|\,q_i^{C}\right)
    +\frac{1}{2}\operatorname{KL}\!\left(p_i^{C,\mathrm{live}}\,\|\,q_i^{C}\right)\right],$$
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{dual-attn-rev}}.$$
  Fixed total consistency weight 1.0 with equal `0.5/0.5` detached/live split; no confidence weighting, no extra mixture budget beyond the equal dual-teacher split, no additional support/cross terms, no v88 main-CE self-exclusion change, no new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; the new helper computes detached per-view full-catalog Euclidean softmax probabilities against detached candidate-table probe rows, forms both the detached normalized-attention teacher mixture (all detached) and the live normalized-attention teacher mixture (attention live, per-view probabilities detached), and evaluates both KL terms against the live fused-anchor full-catalog Euclidean student log-probabilities over the same detached candidate-table probe.
- Backward: per-view directions, per-view probabilities, and candidate-table probe rows are detached inside `torch.no_grad()`; the detached teacher term contributes gradients only through the live fused student; the live teacher term contributes gradients through both the live attention mixture weights and the live fused student path. Candidate-table weights receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient; per-view directions receive zero consistency gradient. The stop-gradient prototype CE boundary remains unchanged; the main full-catalog Euclidean CE remains v3 exact unmasked.
- Conservation/boundaries: both teacher distributions and the student are probability distributions over the same full catalog $C=9913$ per anchor; KL terms are nonnegative and finite (with a `1e-12` clamp only inside `log` for numerical safety); the equal 0.5/0.5 split preserves total unit consistency budget. No parameter tuning or ablation. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking through the stop-gradient Lorentz prototype CE; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.

## Verification

- TDD contract tests for v105: (a) exact equal-budget formula and stop-gradient boundary for `attention_weighted_reverse_consensus_detached_live_teacher_euclidean_loss`: detached reference for per-view probabilities/candidate table, anchor-only fused gradient, zero view/candidate-table grad, non-zero attention grad only on anchor attention rows; (b) training loss decreases and reports `ATTENTION_WEIGHTED_DETACHED_LIVE_TEACHER_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, v3 stop-gradient prototype CE unchanged (`stop_gradient_prototypes=True`, `prototype_weight=1.0`), `reverse_consensus_consistency=True`, teacher aggregation `equal_unit_budget_detached_and_live_attention_probability_mixture`, both mixture flags true with weights `0.5/0.5`, unit consistency weight 1.0, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v105_hyperbolic_rq`, mechanism string and frozen target binding.
- TDD red before implementation: `3 failed in 4.69s` (`v105_tdd_red.txt`).
- Targeted mechanism tests after implementation: `2 passed, 1 deselected` (`v105_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v76-v104 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v105_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v105_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports unchanged v3 dual-geometry CE base plus equal-budget detached/live attention teacher mixture consistency at total unit weight 1.0 with no confidence weighting, no additional support/cross terms, and no v88 main-CE self-exclusion terms.
- Frozen build: target sha256 `c42bafaffce2d0365fbc7d321a8bae8cd25adbd91db79525f2f3cee8ba210ac1`, content digest `3419694addbb036a6d1c9fd9b201f6f85a0bd08ed14fb6ca99e014a46f632d86`; 500 epochs, `initial_loss=18.216214`, `final_loss=15.546567`; training top1/top5/top10 `0.053125/0.146074/0.201989`; outer-validation top1/top5/top10 `0.030789/0.075090/0.097018`; target coordinates norm 1.0, mean pairwise cosine `0.065118`, effective rank `18.800949`.
