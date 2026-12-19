# MotifGraphSID v113 Self-Inclusive Live-View Hyperbolic Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded).

## Mechanism Change (one hypothesis)

Build on accepted v111 and keep its live-view resolver fields: remove the Euclidean reverse-consensus branch; use a single attention-weighted hyperbolic reverse-consensus KL at fixed unit weight 1.0 with **LIVE per-view teacher views, DETACHED normalized attention weights, detached fused prototypes, and a live fused-anchor Lorentz prototype student**. Change only the support convention: remove the anchor self exclusion in both teacher and student distributions so the consistency distributions range over the complete valid prototype catalog $P=9885$, matching the self-inclusive full-catalog convention of the accepted v41 Euclidean reverse consensus.

- Per-view teacher logits from LIVE view directions against detached fused prototypes over all $j\in P$ with NO self mask:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_{j\in P}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- Detached normalized attention weights aggregate live per-view probabilities in probability space:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    p_i^{\mathrm{H,attn}}=\sum_v w_{i,v}\,p_{i,v}^{\mathrm{H}}.$$
- Live fused-anchor Lorentz prototype student over the same complete support with NO self mask:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
- Directed reverse-consensus objective:
  $$L_{\text{attn-rev-H,self-incl}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{\mathrm{H,attn}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz,main}}+1.0\,L_{\text{attn-rev-H,self-incl}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The helper computes self-inclusive per-view Lorentz prototype logits from live view directions against detached fused prototypes, aggregates live per-view probabilities with detached normalized attention weights to form the teacher, and computes self-inclusive live fused-anchor Lorentz prototype student logits against detached fused prototypes.
- Backward: because the teacher views and fused anchor are live, reverse-consensus gradients reach live view projections and live fused anchor rows only. Attention weights, fused prototypes and candidate table receive zero reverse-consensus gradient. The v3 main full-catalog Euclidean CE and stop-gradient self-excluded Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same complete valid prototype support $P$ per anchor; KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v113: (a) exact self-inclusive formula and stop-gradient boundary for `attention_weighted_live_view_self_inclusive_reverse_consensus_lorentz_consistency_loss`, verifying live view gradients on anchor rows only, live fused-anchor gradients, zero attention gradient, and equality against the explicit no-mask teacher/student KL; (b) training loss decreases and reports `ATTENTION_WEIGHTED_LIVE_VIEW_SELF_INCLUSIVE_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, Euclidean reverse-consensus branch absent, hyperbolic branch present at weight `1.0`, live view teacher flags true, detached attention flags true, prototype stop-gradient, reused prototype logits false, self-exclusion false/self-inclusion true, v3 main unchanged, unit-norm fused coordinates; (c) active trainer identity and mechanism string.
- TDD red before implementation: `2 failed, 1 passed` (`v113_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed` (`v113_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108/v109/v110/v111/v112 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v113_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v113_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus attention-weighted self-inclusive live-view hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `25fa1083ceef4f112a67e54a32f0ca5144a5f32bb282283e1a5eb83604815851`, content digest `ec1acd60371696aa14de867561ca17963fcf36b44dc20657f76de81e071f8e97`; 500 epochs, `initial_loss=18.220334`, `final_loss=15.396671`; training top1/top5/top10 `0.048516/0.130023/0.177084`; outer-validation top1/top5/top10 `0.030869/0.078286/0.100012`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.132497`, effective rank `17.560781`, top1 variance fraction `0.120032`.
