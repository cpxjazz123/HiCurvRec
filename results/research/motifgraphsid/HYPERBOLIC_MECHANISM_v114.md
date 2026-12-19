# MotifGraphSID v114 Live-View Teacher Euclidean Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3/v41 dual-geometry next-item ranking base unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded), plus one fixed unit-weight attention-weighted probability-space full-catalog Euclidean reverse-consensus term.

## Mechanism Change (one hypothesis)

Keep the v41 Euclidean reverse-consensus structure exactly (full-catalog $C=9913$ distributions with no self mask, detached normalized attention weights, detached candidate-table probe, live fused-anchor Euclidean candidate-table student, fixed unit weight 1.0), but make the per-view Euclidean teacher distributions use **LIVE view directions** instead of detached view directions. This transfers the live-view ingredient that improved hyperbolic reverse consensus (v108 -> v111) to the strongest overall v41 Euclidean reverse-consensus branch; teacher attention remains detached (v104/v112 showed live attention regresses), and the candidate-table probe remains detached.

- Per-view teacher logits from LIVE view directions against the detached candidate-table probe over the full catalog $C=9913$ with NO self mask:
  $$\ell_{i,v,j}^{\mathrm{E,teacher}}=z_{i,v}^{\mathrm{dir}}\,\big(\operatorname{sg}(W_c[j])\big)^\top,\qquad
    p_{i,v}^{\mathrm{E}}=\operatorname{softmax}_{j\in C}\!\left(\ell_{i,v,j}^{\mathrm{E,teacher}}\right).$$
- Detached normalized attention weights aggregate live per-view probabilities in probability space:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    p_i^{\mathrm{E,live\text{-}view}}=\sum_v w_{i,v}\,p_{i,v}^{\mathrm{E}}.$$
- Live fused-anchor Euclidean candidate-table student over the same full catalog:
  $$\ell_{i,j}^{\mathrm{E,student}}=z_i^{\mathrm{fused}}\,\big(\operatorname{sg}(W_c[j])\big)^\top,\qquad
    q_i^{\mathrm{E}}=\operatorname{softmax}_{j\in C}\!\left(\ell_{i,j}^{\mathrm{E,student}}\right).$$
- Directed reverse-consensus objective:
  $$L_{\text{rev-E,live-view}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{\mathrm{E,live\text{-}view}}\,\|\,q_i^{\mathrm{E}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+1.0\,L_{\text{rev-E,live-view}}.$$
  No hyperbolic reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The helper builds per-view Euclidean teacher probabilities from live per-view directions against the detached candidate-table probe, aggregates them with detached normalized attention weights, and computes the live fused-anchor Euclidean candidate-table student distribution.
- Backward: because the teacher views and fused anchor are live, reverse-consensus gradients reach live view projections and live fused anchor rows only. Attention weights, candidate table and fused prototypes receive zero reverse-consensus gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same full catalog $C$ per anchor; KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v114: (a) exact formula and stop-gradient boundary for `attention_weighted_live_view_reverse_consensus_euclidean_consistency_loss`, verifying live view gradients on anchor rows only, live fused-anchor gradients, zero attention gradient, zero candidate-table gradient, and equality against explicit live-view teacher/student KL; (b) training loss decreases and reports `ATTENTION_WEIGHTED_LIVE_VIEW_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, v41 Euclidean reverse-consensus branch present at weight `1.0`, hyperbolic reverse-consensus branch absent, live view teacher flags true, detached attention flags true, detached candidate-table probe, v3 main unchanged, unit-norm fused coordinates; (c) active trainer identity and mechanism string.
- TDD red before implementation: `2 failed, 1 passed` (`v114_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed` (`v114_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108-v113 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v114_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v114_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus live-view teacher Euclidean reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `70539a5a0096454280d5cac33de34ad14e9d70756b663bcf9c2b1782219ada04`, content digest `736040ad3ba90d83cf72551bc5e841aa28d604a97d4b6dd4adb4a2c7dccc93b1`; 500 epochs, `initial_loss=18.216214`, `final_loss=15.514068`; training top1/top5/top10 `0.043301/0.121250/0.166168`; outer-validation top1/top5/top10 `0.027390/0.075899/0.098515`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.129991`, effective rank `14.925488`, top1 variance fraction `0.146011`.
