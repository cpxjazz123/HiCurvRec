# MotifGraphSID v121 Reverse-KL Attention-Weighted Live-View Hyperbolic Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded; main CE prototype stop-gradient boundary preserved).

## Mechanism Change (one hypothesis)

Build on the accepted v111 boundary and keep its Euclidean-absent, attention-weighted probability-space structure: one hyperbolic reverse-consensus term over the self-excluded valid prototype support $P=9885$ with LIVE per-view teacher directions, detached fused prototypes, detached normalized attention weights, anchor self column masked, and live fused-anchor Lorentz student reusing the live stop-gradient prototype CE logits. Change only the KL direction: replace directed forward $\operatorname{KL}(p\|q)$ (v111) with **reverse** $\operatorname{KL}(q\|p)$.

- Per-view teacher distributions from LIVE view directions against DETACHED fused prototypes, self column masked:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad j\in P,\; j\ne\mathrm{self}(i),$$
  $$p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- Detached normalized attention weights aggregate live per-view probabilities in probability space:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    p_i^{\mathrm{H,attn}}=\sum_v w_{i,v}\,p_{i,v}^{\mathrm{H}}.$$
- Live fused-anchor Lorentz student against the same DETACHED fused prototypes, reusing the live stop-gradient prototype CE logits with the same self mask:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
- Reverse-KL reverse-consensus objective:
  $$L_{\text{reverse-kl-rev-H}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(q_i^{\mathrm{H,fused}}\,\|\,p_i^{\mathrm{H,attn}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+\mathcal 1.0\,L_{\text{reverse-kl-rev-H}}.$$
  No Euclidean reverse-consensus branch; no confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The consistency helper computes per-view teacher probabilities from live view anchor rows against detached fused prototypes with the anchor self column masked, aggregates them with detached normalized attention weights, computes the live fused-anchor Lorentz student probabilities, and evaluates reverse KL `sum_j q_j (log q_j - log p_j)`.
- Backward: consistency gradients reach live view projections and live fused anchor rows only; attention weights, fused prototype rows and candidate table receive zero consistency gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; reverse KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v121: reverse-KL formula and stop-gradient boundary for `attention_weighted_live_view_reverse_kl_reverse_consensus_lorentz_consistency_loss` verifying live view/fused-anchor gradients only, zero non-anchor fused gradient, zero attention gradient, and recomputation equivalence with `prototype_logits=None`; training loss decreases and reports reverse-KL flags with Euclidean branch absent and hyperbolic branch present; active trainer identity.
- TDD red before implementation: `3 failed` (`v121_tdd_red.txt`); targeted mechanism tests after implementation: `3 passed in 50.23s` (`v121_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108-v120 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v121_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v121_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus reverse-KL attention-weighted live-view hyperbolic reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `d0aa2d897f5c90fb498be2b999dd9b1a7669af13edc26ef644b219675fd9f632`, content digest `41b2c85dd733fcdf1f0305e0fa93187d1dbbdd8eb149cfd3032a08bbc149a17d`; 500 epochs, `initial_loss=18.220369`, `final_loss=15.396625`; training top1/top5/top10 `0.048516/0.129781/0.177125`; outer-validation top1/top5/top10 `0.030869/0.078408/0.100134`; target coordinates effective rank `17.561375`, mean pairwise cosine `0.132484`, top1 variance fraction `0.120019`.
- Frozen build statistics are recorded in `motifgraphsid_target_v121_hyperbolic_stats.json` and `v121_build_target.txt`.
