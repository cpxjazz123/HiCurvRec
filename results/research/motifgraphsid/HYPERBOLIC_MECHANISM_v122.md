# MotifGraphSID v122 Attention-Weighted Geometric-Mean (Log-Opinion-Pool) Live-View Hyperbolic Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded; main CE prototype stop-gradient boundary preserved).

## Mechanism Change (one hypothesis)

Build on the accepted v111 attention-weighted probability-space boundary and keep its LIVE per-view teacher directions, DETACHED fused prototypes, detached normalized attention weights, self-excluded support $P=9885$, fixed unit consistency weight $1.0$, directed forward KL, live fused-anchor Lorentz student reusing the live stop-gradient prototype CE logits, and Euclidean-absent reverse-consensus branch. Change only the teacher view aggregation from attention-weighted arithmetic probability mean $p_i^{\mathrm{attn}}=\sum_v w_{i,v}p_{i,v}$ to the attention-weighted **geometric mean / log-opinion pool** in probability space, normalized after self exclusion.

- Per-view teacher distributions over the self-excluded valid support $P$:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad j\in P,\; j\ne\mathrm{self}(i),$$
  $$p_{i,v,j}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- Detached normalized attention weights aggregate per-view **log probabilities** (geometric mean / product-of-experts log-opinion pool), followed by self-excluded normalization:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    \log \tilde p_{i,j}^{\mathrm{H,geo}}=\sum_v w_{i,v}\log p_{i,v,j}^{\mathrm{H}},$$
  $$\log p_{i,j}^{\mathrm{H,geo}}=\operatorname{log\_softmax}_{j\in P,\;j\ne\mathrm{self}(i)}\!\left(\operatorname{mask}_{\mathrm{self}}\!\left(\log\tilde p_{i,j}^{\mathrm{H,geo}}\right)\right),\qquad
    p_{i,j}^{\mathrm{H,geo}}=\exp\!\left(\log p_{i,j}^{\mathrm{H,geo}}\right).$$
- Live fused-anchor Lorentz student against the same DETACHED fused prototypes, reusing the live stop-gradient prototype CE logits with the same self mask:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
- Geometric-mean forward-KL reverse-consensus objective:
  $$L_{\text{geo-mean-rev-H}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(p_i^{\mathrm{H,geo}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+\mathcal 1.0\,L_{\text{geo-mean-rev-H}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter. Geometric mean penalizes views assigning low probability to a prototype, testing a conservative consensus intersection rather than arithmetic mean agreement.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces live per-view directions, masked attention and live fused directions. The consistency helper computes per-view log-probabilities from live view anchor rows against detached fused prototypes with the anchor self column masked, forms the detached-attention weighted sum of log per-view probabilities, masks the self column, applies `log_softmax` normalization to obtain the geometric-mean teacher, computes the live fused-anchor Lorentz student, and evaluates forward KL `sum_j p_j (log p_j - log q_j)`.
- Backward: consistency gradients reach live view projections and live fused anchor rows only; attention weights, fused prototype rows and candidate table receive zero consistency gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; geometric-mean teacher is normalized over the same support; forward KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v122: geometric-mean (log-opinion-pool) formula and stop-gradient boundary for `attention_weighted_live_view_geometric_mean_reverse_consensus_lorentz_consistency_loss` verifying live view/fused-anchor gradients only, zero non-anchor fused gradient, zero attention gradient, and recomputation equivalence with `prototype_logits=None`; training loss decreases and reports geometric-mean flags with Euclidean branch absent and hyperbolic branch present; active trainer identity.
- TDD red before implementation: `3 failed` (`v122_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed in 35.12s` (`v122_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108-v121 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v122_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v122_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus attention-weighted geometric-mean (log-opinion-pool) live-view hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `f6499bae3a5cf868d0ac113cd38d08e08cb7b7f48ded670e4fd6bb716820d26d`, content digest `0c593b41fa56f29f7bf092bd596bb75bcd45f1a42851f9bda032184d135b0043`; 500 epochs, `initial_loss=18.220269`, `final_loss=15.396130`; training top1/top5/top10 `0.048516/0.129902/0.177205`; outer-validation top1/top5/top10 `0.030869/0.078327/0.099931`; target coordinates effective rank `17.564606`, mean pairwise cosine `0.132423`, top1 variance fraction `0.119917`.
- Frozen build statistics are recorded in `motifgraphsid_target_v122_hyperbolic_stats.json` and `v122_build_target.txt`.
