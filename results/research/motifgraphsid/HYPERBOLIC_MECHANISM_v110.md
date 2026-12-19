# MotifGraphSID v110 Attention-Weighted Dual-Geometry Logit-Consensus Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded).

## Mechanism Change (one hypothesis)

Preserve v41's detached attention-weighted full-catalog Euclidean probability-space reverse consensus exactly, and replace only the hyperbolic reverse-consensus teacher aggregation from v108/v109's probability-space mean to a detached **attention-weighted logit-space consensus** over the self-excluded valid prototype support $P=9885$, at fixed unit weight 1.0 per branch.

- **Euclidean branch (v41, full catalog $C=9913$):** unchanged from v41,
  $$p_i^{\mathrm{E,attn}}=\sum_v \operatorname{sg}(w_{i,v})\operatorname{softmax}_j\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_{c,j})^\top\right),\qquad
  q_i^{\mathrm{E}}=\operatorname{softmax}_j\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_{c,j})^\top\right),$$
  $$L_{\mathrm{rev,E}}=\frac1{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{\mathrm{E,attn}})\,\|\,q_i^{\mathrm{E}}\right).$$
- **Hyperbolic logit-consensus branch (valid self-excluded support $P=9885$):**
  $$\ell_{i,v,j}^{\mathrm{H}}= -d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),$$
  $$\bar{\ell}_{i,j}^{\mathrm{H}}=\sum_v w_{i,v}\,\ell_{i,v,j}^{\mathrm{H}},\qquad w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},$$
  $$\bar{\ell}_{i,j}^{\mathrm{H}}=\operatorname{mask}_{j\ne\mathrm{self}(i)}\!\left(\bar{\ell}_{i,j}^{\mathrm{H}}\right)\text{ with }\texttt{NO\_SELF\_LOGIT},\qquad
  p_i^{\mathrm{H,logit}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\bar{\ell}_{i,j}^{\mathrm{H}}\right).$$
  The live fused-anchor Lorentz prototype student reuses the live stop-gradient prototype CE logits over the same self-excluded $P$:
  $$q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right)\right),$$
  $$L_{\mathrm{rev,H,logit}}=\frac1{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{\mathrm{H,logit}})\,\|\,q_i^{\mathrm{H,fused}}\right).$$
- Total loss:
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+1.0\,L_{\mathrm{rev,E}}+1.0\,L_{\mathrm{rev,H,logit}}.$$
  No confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The v41 Euclidean branch keeps probability-space attention aggregation and detached candidate-table probe. The new hyperbolic branch aggregates detached per-view Lorentz prototype logits with detached normalized attention weights in logit space, masks the anchor self column and applies one teacher softmax; the live fused-anchor Lorentz student reuses live stop-gradient prototype CE logits.
- Backward: both reverse-consensus terms send gradients only to live fused anchor rows. View directions, attention weights, candidate-table probe rows and fused prototypes are detached and receive zero consistency gradient. v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE boundaries unchanged. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: both teacher/student pairs are probability distributions over their supports; both KL terms are nonnegative and finite; fixed unit weight each; no validation/test labels read by training.

## Verification

- TDD contract tests for v110: (a) exact formula and stop-gradient boundary for `attention_weighted_dual_geometry_logit_consensus_loss` as the unit-weight sum of v41 Euclidean probability-space consistency and attention-weighted logit-space Lorentz prototype consensus, verifying anchor-only fused gradient and zero gradients for view directions, attention weights and candidate-table probe, plus identical value when reusing live prototype logits; (b) training loss decreases and reports `ATTENTION_WEIGHTED_DUAL_GEOMETRY_LOGIT_CONSENSUS_MODEL`, v41 Euclidean branch preserved at weight 1.0, hyperbolic logit-consensus flag true / probability-mean flag false, detached teacher/probe/prototype flags, anchor-only consistency gradients, v3 main objective unchanged, unit-norm fused coordinates; (c) active trainer identity and mechanism string.
- TDD red before implementation: `3 failed` (`v110_tdd_red.txt`).
- Targeted mechanism tests after implementation: `3 passed` (`v110_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108/v109 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v110_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v110_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus v41 Euclidean reverse consensus and attention-weighted logit-space hyperbolic consensus at fixed unit weight 1.0 per branch.
- Frozen build: target sha256 `ae260f1ead66018f44ad5f72b78f15ff9a7419897ccef14271478a0b65dddb8b`, content digest `ac23e6c5de8e93930aeda3eca5a72a1e53a6b2cb9aff35a677a469f8adb7e621`; 500 epochs, `initial_loss=18.220331`, `final_loss=15.790171`; training top1/top5/top10 `0.058907/0.169645/0.245735`; outer-validation top1/top5/top10 `0.030263/0.076425/0.095966`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.035998`, effective rank `25.017827`, top1 variance fraction `0.074553`.
