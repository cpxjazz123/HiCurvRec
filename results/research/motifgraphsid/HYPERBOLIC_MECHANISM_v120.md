# MotifGraphSID v120 Uniform-View Probability-Mean Hyperbolic Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded; main CE prototype stop-gradient boundary preserved).

## Mechanism Change (one hypothesis)

Build on the accepted v111 boundary and keep its Euclidean-absent structure: one hyperbolic reverse-consensus term over the self-excluded valid prototype support $P=9885$ with LIVE per-view teacher directions, detached fused prototypes, self column masked, directed forward KL, and fixed unit weight 1.0. Change only the teacher view weights: replace detached attention weights with uniform weights over the available-view mask derived from detached positive attention support.

- Available-view mask from detached support:
  $$m_{i,v}=\mathbf{1}\!\left[\operatorname{sg}(a_{i,v})>0\right],\qquad
    u_{i,v}=\frac{m_{i,v}}{\sum_{v'}m_{i,v'}+\epsilon}.$$
- Per-view teacher distributions from LIVE view directions against DETACHED fused prototypes, self column masked:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad j\in P,\; j\ne\mathrm{self}(i),$$
  $$p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- Uniform probability-space teacher mean over available views:
  $$p_i^{\mathrm{H,uniform}}=\sum_v u_{i,v}\,p_{i,v}^{\mathrm{H}}.$$
- Live fused-anchor Lorentz prototype student against the same DETACHED fused prototypes, reusing the live stop-gradient prototype CE logits with the same self mask:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
- Directed reverse-consensus objective:
  $$L_{\text{uniform-view-rev-H}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{\mathrm{H,uniform}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+\mathcal 1.0\,L_{\text{uniform-view-rev-H}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions; unavailable views have zero attention weight. The consistency helper reads the detached positive attention support to form the available-view mask, normalizes it to uniform weights, computes per-view teacher distributions from LIVE view anchor rows against detached fused prototypes with the anchor self column masked, and averages them uniformly in probability space. The fused-anchor student reuses the detached-prototype stop-gradient prototype CE logits over the same self-excluded support.
- Backward: consistency gradients reach live view projections and live fused anchor rows only; attention weights and fused prototype rows receive zero consistency gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; uniform available-view weights are nonnegative and sum to one; KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v120: (a) exact uniform-view probability-mean formula and stop-gradient boundary for `live_view_uniform_probability_mean_reverse_consensus_lorentz_consistency_loss`, verifying available-view uniform weighting from detached positive attention support (zero-attention view contributes zero and receives zero gradient), live view gradients on anchor rows only, live fused anchor gradients only, zero gradient on non-anchor fused rows including prototype rows, zero attention gradient, and recomputation equivalence with `prototype_logits=None`; (b) training loss decreases and reports `LIVE_VIEW_UNIFORM_PROBABILITY_MEAN_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, Euclidean reverse-consensus branch absent, hyperbolic branch present at weight `1.0`, live view teacher flags true, detached attention/prototype flags true, uniform probability-mean flag true, logit-consensus/per-view-KL/live-prototype flags false, main stop-gradient prototype CE preserved, v3 main objective unchanged; (c) active trainer identity and mechanism string.
- TDD red before implementation: `2 failed, 1 passed` (`v120_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed` (`v120_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108-v119 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v120_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v120_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus uniform-view probability-mean hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `a2378208062bcc15fa869abe858f22f04bfa1600eff1e7683cc0529177ef616b`, content digest `6438e16eadc68b2b2ac7ba09a637534797a8afe65f2b0d9b4c9d030dc94ae47c`; 500 epochs, `initial_loss=18.220718`, `final_loss=15.406730`; training top1/top5/top10 `0.048112/0.128891/0.175467`; outer-validation top1/top5/top10 `0.030910/0.078124/0.099527`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.133933`, effective rank `17.214492`, top1 variance fraction `0.123455`.
