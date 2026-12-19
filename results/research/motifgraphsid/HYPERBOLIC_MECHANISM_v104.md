# MotifGraphSID v104 Attention-Weighted Live-Attention Teacher Reverse Consensus Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 exact dual-geometry next-item ranking base unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded). Hyperbolic geometry appears only in next-item ranking through the stop-gradient Lorentz prototype CE.

## Mechanism Change (one hypothesis)

- Keep the v41 full-catalog per-view Euclidean probability-space teacher distributions and the v41 live fused-anchor full-catalog Euclidean candidate-table student unchanged. Change only the stop-gradient boundary on the teacher attention mixture weights: aggregate the detached per-view probabilities with **live normalized ViewFusion attention weights** instead of detached weights.
- Per-view detached teacher probabilities over full catalog $C=9913$ (no self mask):
  $$p_{i,v}^{C}=\operatorname{softmax}_{j\in C}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_{c,j})^\top\right).$$
- Live normalized attention weights from the masked `ViewFusion` attention vector:
  $$w_{i,v}=\frac{a_{i,v}}{\max\!\left(\sum_{v'}a_{i,v'},10^{-12}\right)}.$$
- Live-attention probability-space teacher:
  $$p_i^{C}=\sum_{v=1}^{V} w_{i,v}\,p_{i,v}^{C}.$$
- Unchanged v41 student over the same full catalog $C=9913$:
  $$q_i^{C}=\operatorname{softmax}_{j\in C}\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_{c,j})^\top\right).$$
- Directed consistency objective without detaching $p_i^{C}$:
  $$L_{\text{live-attn-rev}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{C}\,\|\,q_i^{C}\right),$$
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{live-attn-rev}}.$$
  Fixed unit consistency weight 1.0; no confidence weighting, no extra mixture budget, no additional support/cross terms, no v88 main-CE self-exclusion change, no new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; the new helper computes detached per-view full-catalog Euclidean softmax probabilities against detached candidate-table probe rows, renormalizes the live attention weights over the valid views, forms the live attention-weighted probability mixture teacher, and evaluates the live fused-anchor full-catalog Euclidean student log-probabilities against the same detached candidate-table probe.
- Backward: per-view directions, per-view probabilities, and candidate-table probe rows are detached inside `torch.no_grad()`; only attention weights in the teacher mixture and live fused anchor rows in the student distribution retain gradients. Consistency gradients reach attention parameters through both the live teacher mixture weights and the fused anchor path; candidate-table weights receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient; per-view directions receive zero consistency gradient. The stop-gradient prototype CE boundary remains unchanged; the main full-catalog Euclidean CE remains v3 exact unmasked.
- Conservation/boundaries: teacher and student are probability distributions over the same full catalog $C=9913$ per anchor; live attention rows are nonnegative and renormalized to sum to 1 over valid views; KL is nonnegative and finite (with a `1e-12` clamp only inside `log` for numerical safety); no parameter tuning or ablation. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking through the stop-gradient Lorentz prototype CE; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.

## Verification

- TDD contract tests for v104: (a) exact formula and stop-gradient boundary for `attention_weighted_reverse_consensus_live_attention_teacher_euclidean_loss`: per-view probabilities and candidate table in detached reference, anchor-only fused gradient, zero view/candidate-table grad, non-zero attention grad only on anchor attention rows; (b) training loss decreases and reports `ATTENTION_WEIGHTED_LIVE_ATTENTION_TEACHER_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, v3 stop-gradient prototype CE unchanged (`stop_gradient_prototypes=True`, `prototype_weight=1.0`), `reverse_consensus_consistency=True`, teacher aggregation `attention_weighted_live_probability_mean`, `teacher_attention_detached=False`, `live_attention_teacher_gradient=True`, unit consistency weight 1.0, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v104_hyperbolic_rq`, mechanism string and frozen target binding.
- TDD red before implementation: `3 failed in 4.73s` (`v104_tdd_red.txt`).
- Targeted mechanism tests after implementation: `2 passed, 1 deselected` (`v104_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v76-v103 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v104_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v104_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports unchanged v3 dual-geometry CE base plus single live-attention probability-space teacher reverse consensus term at fixed unit weight 1.0 with no mixture budget, no confidence weighting, and no additional support/cross or v88 main-CE self-exclusion terms.
- Frozen build: target sha256 `a4f3a32b9eb35f7505633a2db2043b716e2583d735dd6c0f070062bcb28d457c`, content digest `29ebfbbfd73f2ce955d2d6e8a8bf831d20e7490e3bd1d8091a0d8950f0c76729`; 500 epochs, `initial_loss=18.216214`, `final_loss=15.484211`; training top1/top5/top10 `0.049689/0.136452/0.187232`; outer-validation top1/top5/top10 `0.030141/0.074928/0.097099`; target coordinates norm 1.0, mean pairwise cosine `0.089432`, effective rank `17.268675`.
