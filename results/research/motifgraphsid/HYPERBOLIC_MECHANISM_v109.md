# MotifGraphSID v109 Attention-Weighted Dual-Geometry Reverse Consensus

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded).

## Mechanism Change (one hypothesis)

Combine the v41 Euclidean reverse-consensus branch and the v108 hyperbolic reverse-consensus branch on the same live fused anchor rows, each at fixed unit weight 1.0:

- **Euclidean branch (v41, full catalog $C=9913$):** detached attention-weighted probability-space mean of per-view full-catalog Euclidean softmax distributions,
  $$p_i^{\mathrm{E,attn}}=\sum_v \operatorname{sg}(w_{i,v})\operatorname{softmax}_j\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_{c,j})^\top\right),$$
  matched by the live fused-anchor Euclidean candidate-table student
  $$q_i^{\mathrm{E}}=\operatorname{softmax}_j\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_{c,j})^\top\right),\qquad
  L_{\mathrm{rev,E}}=\frac1{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{\mathrm{E,attn}})\,\|\,q_i^{\mathrm{E}}\right).$$
- **Hyperbolic branch (v108, valid self-excluded prototype support $P=9885$):** detached per-view Lorentz prototype probabilities
  $$\ell_{i,v,j}^{\mathrm{H}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H}}\right),$$
  aggregated in probability space with detached normalized attention weights
  $$p_i^{\mathrm{H,attn}}=\sum_v w_{i,v}\,p_{i,v}^{\mathrm{H}},\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right)\right),$$
  $$L_{\mathrm{rev,H}}=\frac1{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{\mathrm{H,attn}})\,\|\,q_i^{\mathrm{H,fused}}\right).$$
  The hyperbolic student reuses the live stop-gradient prototype CE logits over the same self-excluded support $P$.
- Total loss:
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+1.0\,L_{\mathrm{rev,E}}+1.0\,L_{\mathrm{rev,H}}.$$
  No confidence weighting, mixture weight search, extra support/cross terms, or new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The combined helper evaluates the v41 Euclidean reverse-consensus KL and the v108 hyperbolic prototype reverse-consensus KL as a unit-weight sum.
- Backward: both reverse-consensus terms send gradients only to live fused anchor rows. View directions, attention weights, candidate-table probe rows and fused prototypes are detached and receive zero consistency gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: both teacher/student pairs are probability distributions over their respective catalog supports; both KL terms are nonnegative and finite; fixed unit weight each; no validation/test labels are read by training.

## Verification

- TDD contract tests for v109: (a) exact formula and stop-gradient boundary for `attention_weighted_dual_geometry_reverse_consensus_loss` as the unit-weight sum of the Euclidean and hyperbolic helpers, verifying anchor-only fused gradient and zero gradients for view directions, attention weights and candidate-table probe, plus identical value when reusing live prototype logits; (b) training loss decreases and reports `ATTENTION_WEIGHTED_DUAL_GEOMETRY_REVERSE_CONSENSUS_MODEL`, both branches enabled at weight `1.0`, detached teacher/probe/prototype flags, anchor-only consistency gradients, v3 main objective unchanged, unit-norm fused coordinates; (c) active trainer identity and mechanism string.
- TDD red before implementation: `3 failed` (`v109_tdd_red.txt`).
- Targeted mechanism tests after implementation: `3 passed` (`v109_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v108 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v109_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v109_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus attention-weighted dual-geometry reverse consensus at fixed unit weight 1.0 per branch.
- Frozen build: target sha256 `99ef039acb9b0d3e5493a4a4082b9d6c527e40702ac81e8747606e27bbf10ded`, content digest `278bb08190f8b8c7274e62367016ad07789e6dcc1e4879fe7d478979ad567188`; 500 epochs, `initial_loss=18.220338`, `final_loss=15.790021`; training top1/top5/top10 `0.058785/0.169160/0.245128`; outer-validation top1/top5/top10 `0.030303/0.076344/0.096047`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.036128`, effective rank `24.988776`, top1 variance fraction `0.074642`.
