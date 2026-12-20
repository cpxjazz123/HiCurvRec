# MotifGraphSID v119 Live-View Per-View KL Hyperbolic Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded; main CE prototype stop-gradient boundary preserved).

## Mechanism Change (one hypothesis)

Build on the accepted v111 boundary and keep its Euclidean-absent structure: one attention-weighted hyperbolic reverse-consensus term over the self-excluded valid prototype support $P=9885$ with LIVE per-view teacher directions, DETACHED normalized attention weights, DETACHED fused prototypes, directed forward KL, and fixed unit weight 1.0. Change only the teacher aggregation objective from the mixed probability teacher $\mathrm{KL}(\sum_v w_{i,v} p_{i,v}\Vert q_i)$ to the attention-weighted mean of per-view KLs $\sum_v w_{i,v}\mathrm{KL}(p_{i,v}\Vert q_i)$ against the same live fused-anchor student $q_i$.

- Per-view teacher distributions from LIVE view directions against DETACHED fused prototypes, self column masked:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad j\in P,\; j\ne\mathrm{self}(i),$$
  $$p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- Detached normalized attention weights:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}.$$
- Live fused-anchor Lorentz prototype student against the same DETACHED fused prototypes, reusing the live stop-gradient prototype CE logits with the same self mask:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
- Attention-weighted per-view KL average objective:
  $$L_{\text{live-view-per-view-kl-rev-H}}=\frac{1}{|A|}\sum_{i\in A}\sum_v w_{i,v}\operatorname{KL}\!\left(p_{i,v}^{\mathrm{H}}\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+\mathcal 1.0\,L_{\text{live-view-per-view-kl-rev-H}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The consistency helper computes each per-view teacher distribution from LIVE view anchor rows against detached fused prototypes with the anchor self column masked, computes KL against the live fused-anchor student distribution, and aggregates those per-view KLs with detached normalized attention weights.
- Backward: consistency gradients reach live view projections and live fused anchor rows only; attention weights and fused prototype rows receive zero consistency gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; every per-view KL is nonnegative and finite; attention weights are normalized nonnegative weights; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v119: (a) exact attention-weighted per-view KL formula and stop-gradient boundary for `attention_weighted_live_view_per_view_kl_reverse_consensus_lorentz_consistency_loss`, verifying live view gradients on anchor rows only, live fused anchor gradients only, zero gradient on non-anchor fused rows including prototype rows, zero attention gradient, and recomputation equivalence with `prototype_logits=None`; (b) training loss decreases and reports `ATTENTION_WEIGHTED_LIVE_VIEW_PER_VIEW_KL_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, Euclidean reverse-consensus branch absent, hyperbolic branch present at weight `1.0`, live view teacher flags true, detached attention/prototype flags true, per-view KL flag true, logit-consensus and live-prototype flags false, main stop-gradient prototype CE preserved, v3 main objective unchanged; (c) active trainer identity and mechanism string.
- TDD red before implementation: `2 failed, 1 passed` (`v119_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed` (`v119_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108-v118 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v119_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v119_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus attention-weighted per-view KL hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `39b7adb8c02234d64ba2e68190f6cd17f3a9ae64f249e628d4322d7da63b76b5`, content digest `4bcc5cdb47d8b56d926ed851f83232f54bfee45dbd1d2687fef6b639535f53ad`; 500 epochs, `initial_loss=18.224883`, `final_loss=15.398656`; training top1/top5/top10 `0.048516/0.130549/0.176882`; outer-validation top1/top5/top10 `0.030465/0.077922/0.100214`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.132945`, effective rank `17.883195`, top1 variance fraction `0.120425`.
