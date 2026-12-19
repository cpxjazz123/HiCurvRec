# MotifGraphSID v118 Live-View Hyperbolic Logit-Consensus Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded; main CE prototype stop-gradient boundary preserved).

## Mechanism Change (one hypothesis)

Build on the accepted v111 boundary and keep its Euclidean-absent structure: one attention-weighted hyperbolic reverse-consensus term over the self-excluded valid prototype support $P=9885$ with LIVE per-view teacher directions, DETACHED normalized attention weights, DETACHED fused prototypes, directed forward `KL(teacher||student)`, and fixed unit weight 1.0. Change only the teacher aggregation space from v111 probability-space mean to detached attention-weighted logit-space consensus before one teacher softmax.

- Per-view teacher logits from LIVE view directions against DETACHED fused prototypes, self column masked:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad j\in P,\; j\ne\mathrm{self}(i).$$
- Detached normalized attention weights aggregate live per-view logits in logit space, then one softmax forms the teacher distribution:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    \ell_{i,j}^{\mathrm{T}}=\sum_v w_{i,v}\,\ell_{i,v,j}^{\mathrm{H,teacher}},\qquad
    p_i^{\mathrm{H,logit}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{T}}\right).$$
- Live fused-anchor Lorentz prototype student against the same DETACHED fused prototypes, reusing the live stop-gradient prototype CE logits with the same self mask:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
- Directed reverse-consensus objective:
  $$L_{\text{live-view-logit-rev-H}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{\mathrm{H,logit}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+\mathcal 1.0\,L_{\text{live-view-logit-rev-H}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The consistency helper computes per-view logits from LIVE view anchor rows against detached fused prototypes, aggregates them with detached normalized attention weights in logit space, masks the anchor self column, and applies one teacher softmax. The fused-anchor student reuses the detached-prototype stop-gradient prototype CE logits over the same self-excluded support.
- Backward: consistency gradients reach live view projections and live fused anchor rows only; attention weights and fused prototype rows receive zero consistency gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v118: (a) exact live-view logit-consensus formula and stop-gradient boundary for `attention_weighted_live_view_logit_consensus_reverse_consensus_lorentz_consistency_loss`, verifying live view gradients on anchor rows only, live fused anchor gradients only, zero gradient on non-anchor fused rows including prototype rows, zero attention gradient, and recomputation equivalence with `prototype_logits=None`; (b) training loss decreases and reports `ATTENTION_WEIGHTED_LIVE_VIEW_LOGIT_CONSENSUS_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, Euclidean reverse-consensus branch absent, hyperbolic branch present at weight `1.0`, live view teacher flags true, detached attention/prototype flags true, live-prototype false and prototype gradient false, main stop-gradient prototype CE preserved, v3 main objective unchanged; (c) active trainer identity and mechanism string.
- TDD red before implementation: `2 failed, 1 passed` (`v118_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed` (`v118_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108-v117 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v118_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v118_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus live-view logit-consensus hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `f6499bae3a5cf868d0ac113cd38d08e08cb7b7f48ded670e4fd6bb716820d26d`, content digest `0c593b41fa56f29f7bf092bd596bb75bcd45f1a42851f9bda032184d135b0043`; 500 epochs, `initial_loss=18.220269`, `final_loss=15.396130`; training top1/top5/top10 `0.048516/0.129902/0.177205`; outer-validation top1/top5/top10 `0.030869/0.078327/0.099931`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.132423`, effective rank `17.564606`, top1 variance fraction `0.119917`.
