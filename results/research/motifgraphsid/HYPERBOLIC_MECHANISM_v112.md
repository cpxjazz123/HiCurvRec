# MotifGraphSID v112 Attention-Weighted Live-View Live-Attention Hyperbolic Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded).

## Mechanism Change (one hypothesis)

Build on accepted v111 by keeping the v3 main objective and the single attention-weighted hyperbolic reverse-consensus branch (Euclidean reverse-consensus branch absent), with **both teacher views and normalized teacher attention weights live** (fused prototypes remain detached and the live fused-anchor student remains live), at fixed unit weight 1.0.

- Per-view teacher logits from LIVE view directions against detached fused prototypes:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- LIVE normalized attention weights aggregate live per-view probabilities in probability space:
  $$w_{i,v}=\frac{a_{i,v}}{\sum_{v'}a_{i,v'}},\qquad
    p_i^{\mathrm{H,attn}}=\sum_v w_{i,v}\,p_{i,v}^{\mathrm{H}}.$$
- Live fused-anchor Lorentz prototype student over the same self-excluded support $P$:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
  The student reuses the live stop-gradient prototype CE logits over the same support.
- Directed reverse-consensus objective:
  $$L_{\text{attn-rev-H,live-all}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{\mathrm{H,attn}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+1.0\,L_{\text{attn-rev-H,live-all}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The helper computes per-view Lorentz prototype logits from live view directions against detached fused prototypes with the anchor self column masked, aggregates live per-view probabilities using LIVE normalized attention weights to form the teacher, and computes the live fused-anchor Lorentz prototype student reusing live stop-gradient prototype CE logits.
- Backward: because teacher views and teacher attention weights are live, reverse-consensus gradients reach live view projections, live attention weights, and live fused anchor rows. Fused prototypes and candidate table receive zero reverse-consensus gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v112: (a) exact formula and stop-gradient boundary for `attention_weighted_live_view_live_attention_reverse_consensus_lorentz_consistency_loss`, verifying live view gradients, live attention gradients and live fused-anchor gradients on anchor rows only, and identical value when reusing live prototype logits; (b) training loss decreases and reports `ATTENTION_WEIGHTED_LIVE_VIEW_LIVE_ATTENTION_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, Euclidean reverse-consensus branch absent, hyperbolic branch present at weight `1.0`, live view teacher flags true, live attention teacher flags true/detached false, prototype stop-gradient, v3 main unchanged, unit-norm fused coordinates; (c) active trainer identity and mechanism string.
- TDD red before implementation: `3 failed` (`v112_tdd_red.txt`).
- Targeted mechanism tests after implementation: `3 passed` (`v112_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108/v109/v110/v111 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v112_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v112_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus attention-weighted live-view live-attention hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `3d81fc70e9b186619fa103e49c95f4c64815b2a76ba55b9af8cda7894c3b1dc2`, content digest `8aeb173787eed794903022f4e9d6e003f1b784c8a360828ebbdd4dcebc7e9e91`; 500 epochs, `initial_loss=18.220299`, `final_loss=15.407239`; training top1/top5/top10 `0.047384/0.129660/0.175386`; outer-validation top1/top5/top10 `0.030465/0.078569/0.100821`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.133080`, effective rank `17.414235`, top1 variance fraction `0.121898`.
