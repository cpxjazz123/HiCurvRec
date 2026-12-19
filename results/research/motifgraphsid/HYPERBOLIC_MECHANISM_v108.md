# MotifGraphSID v108 Attention-Weighted Hyperbolic Reverse Consensus (v41 minus Euclidean Branch)

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 main next-item ranking objective unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded).

## Mechanism Change (one hypothesis)

Take the v41 attention-weighted reverse consensus experiment and switch **both its teacher and student scoring** from full-catalog Euclidean candidate-table logits to Lorentz hyperbolic prototype-distance logits, **removing the Euclidean reverse-consensus branch** entirely.

- Per-view detached Lorentz prototype probabilities over the valid self-excluded prototype support $P=9885$:
  $$\ell_{i,v,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,teacher}}\right).$$
- Detached attention-weighted probability-space teacher aggregation (matching v41's teacher semantics, now in hyperbolic prototype space):
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    p_i^{\mathrm{H,attn}}=\sum_v w_{i,v}\,p_{i,v}^{\mathrm{H}}.$$
- Live fused-anchor Lorentz prototype student over the same self-excluded support $P$:
  $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_i^{\mathrm{H,fused}}=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
  The student reuses the live stop-gradient prototype CE logits over the same support.
- Directed reverse-consensus objective:
  $$L_{\text{attn-rev-H}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{\mathrm{H,attn}})\,\|\,q_i^{\mathrm{H,fused}}\right),$$
  $$\mathcal L_{\text{fusion}}=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,prototype,Lorentz}}+1.0\,L_{\text{attn-rev-H}}.$$
  The v41 Euclidean reverse-consensus term is absent; no new tunable hyperparameter, confidence weighting, mixture budget, or extra support/cross terms.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions. The new helper computes detached per-view Lorentz prototype probabilities over the self-excluded valid prototype support, aggregates them in probability space with detached normalized attention weights to form the teacher, and scores the live fused anchor against the same detached fused prototypes with the same self mask to form the student distribution.
- Backward: only the live fused anchor rows receive reverse-consensus gradients through the live student Lorentz path. Detached view directions, detached attention weights, detached fused prototypes and the candidate table receive zero reverse-consensus gradient. The v3 main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original boundaries. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid prototype support $P$ per anchor; KL is nonnegative and finite; fixed unit weight 1.0; no validation/test labels are read by training.

## Verification

- TDD contract tests for v108: (a) exact formula and stop-gradient boundary for `attention_weighted_reverse_consensus_lorentz_consistency_loss`, including detached attention-weighted probability-space teacher, live fused-anchor gradient only on valid anchor rows, zero view/attention gradient, and identical value when reusing live prototype logits; (b) training loss decreases and reports `ATTENTION_WEIGHTED_HYPERBOLIC_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, base v3 flags unchanged, `reverse_consensus_consistency_space="valid_catalog_hyperbolic_prototype_logits"`, `reverse_consensus_consistency_teacher_aggregation="attention_weighted_probability_mean"`, `reverse_consensus_euclidean_branch=False`, `reverse_consensus_hyperbolic_branch=True`, weight `1.0`, reused prototype logits, unit-norm fused coordinates; (c) active trainer identity and mechanism string.
- TDD red before implementation: `3 failed` (`v108_tdd_red.txt`).
- Targeted mechanism tests after implementation: `3 passed` (`v108_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v108_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v108_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 main objective unchanged plus attention-weighted hyperbolic-only reverse consensus at fixed unit weight 1.0.
- Frozen build: target sha256 `3393a562adb5cd5faff6089a76735e6d05aadd664619b31ab2068154c75c63db`, content digest `7220ef404e60610d3d832291c313b00bc6c4dec7ad5e657a39a962b934964851`; 500 epochs, `initial_loss=18.220319`, `final_loss=15.364249`; training top1/top5/top10 `0.050012/0.134754/0.183957`; outer-validation top1/top5/top10 `0.030505/0.078488/0.100295`; valid coverage 9,885/9,922; target coordinates norm 1.0, mean pairwise cosine `0.128811`, effective rank `18.744121`, top1 variance fraction `0.112065`.
