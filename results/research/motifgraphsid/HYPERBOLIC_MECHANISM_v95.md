# MotifGraphSID v95 Attention-Weighted Logit-Consensus Prototype-Support Euclidean-to-Lorentz Consistency Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 dual-geometry next-item ranking base: full-catalog 9913 Euclidean CE (v3 exact unmasked) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded via `NO_SELF_LOGIT`).
- v95 adds one directed attention-weighted logit-consensus prototype-support Euclidean-to-Lorentz consistency term at fixed unit weight 1.0, with no mixture weights and no additional tunable hyperparameter.

## Mechanism Change (one hypothesis)

- Detached per-view Euclidean prototype-support logits over valid self-excluded prototype catalog $P=9885$:
  $$l_{i,v,j}=\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_c[\text{prototype\_table\_rows}])^\top,\qquad j\in P.$$
- Detached attention-normalized logit-consensus aggregation:
  $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
    \bar{\ell}_{i,j}=\sum_v w_{i,v}\,l_{i,v,j}.$$
- Mask the anchor self prototype column and form a single teacher softmax:
  $$p_i^{\mathrm{E,attn\text{-}logit},P}=\operatorname{softmax}_{j\in P,\; j\ne \mathrm{self}(i)}\!\left(\bar{\ell}_{i,j}\right).$$
- Student distribution over the same self-excluded $P=9885$ support:
  - Live fused anchor $z_i^{\mathrm{fused}}$ scored against detached fused-unit prototypes $\operatorname{sg}(z_j^{\mathrm{fused}})$ under Lorentz hyperboloid distance with curvature $c=1$ and origin tangent-chart stable distance (eps `1e-6`):
    $$\ell_{i,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(z_i^{\mathrm{fused}},\operatorname{sg}(z_j^{\mathrm{fused}})\right),\qquad
      q_i^{\mathrm{Lorentz},P}=\operatorname{softmax}_{j\in P,\; j\ne \mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,student}}\right).$$
  - When the prototype support aligns with the full prototype CE support, the trainer reuses the live stop-gradient prototype logits `p_logits` from prototype CE; otherwise it computes the same self-excluded Lorentz prototype student through the helper.
- Directed consistency objective:
  $$L_{\text{cross}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{\mathrm{E,attn\text{-}logit},P})\,\|\,q_i^{\mathrm{Lorentz},P}\right),$$
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{cross}}.$$

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; the logit-consensus helper computes detached per-view Euclidean prototype-support logits against detached candidate-table probe rows, aggregates them with detached normalized attention weights in logit space, masks the anchor self prototype column with `NO_SELF_LOGIT`, applies one softmax to obtain the teacher distribution, and computes/reuses live fused anchor Lorentz prototype student log-probabilities against detached fused prototypes with the same self mask.
- Backward: teacher probabilities, per-view directions, attention weights, candidate-table probe rows, and Lorentz prototypes are detached; only live fused anchor rows receive consistency gradients through the live Lorentz student path. Candidate-table weights receive zero consistency gradient; view projections/attention parameters receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient. Stop-gradient prototype CE boundary remains unchanged; main full-catalog Euclidean CE remains v3 unmasked.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid-prototype catalog $P=9885$ per anchor; KL is nonnegative and finite; fixed unit consistency weight 1.0, no mixture budget, no confidence weighting, no additional support/cross terms, no v88 main-CE self-exclusion change, no parameter tuning or ablation. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking objectives (stop-gradient Lorentz prototype CE and the live Lorentz student of cross consistency); RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent directions.

## Verification

- TDD tests written before implementation (`v95_tdd_red.txt`, 5 failed / 4 passed): (a) exact formula and stop-gradient boundary for `attention_weighted_logit_consensus_prototype_support_euclidean_to_lorentz_consistency_loss` (anchor-only fused gradient, zero candidate/view/attention grad for detached inputs); (b) training loss decreases and reports `ATTENTION_WEIGHTED_LOGIT_CONSENSUS_PROTOTYPE_SUPPORT_EUCLIDEAN_TO_LORENTZ_CONSISTENCY_MODEL`, logit-consensus teacher flags, directed cross-geometry flags, unit consistency weight 1.0, cross geometry support 20 in synthetic test, reuse-prototype-logits true, no confidence weighting, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v95_hyperbolic_rq`, mechanism string and frozen target binding.
- Targeted mechanism tests after implementation: `2 passed, 1 deselected in 40.00s` (`v95_tdd_green_targeted.txt`).
- Full candidate suite: `75 passed in 17.74s` (`v95_pytest_full.txt`).
- Additional full candidate-tree tests cover existing v3/v41/v76-v85/v94 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v95_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v95_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports single directed attention-weighted logit-consensus prototype-support Euclidean-to-Lorentz consistency term at fixed unit weight 1.0, with no confidence weighting, no mixture budget, and no additional v82/v84/v85 support/cross or v88 main-CE self-exclusion terms.
- Frozen build: 500 epochs, cross_geometry_support 9885, reused prototype logits true, initial loss 18.235024, final loss 15.614385, outer-validation top1 0.030869 / top5 0.077963 / top10 0.100457; target coordinates norm 1.0, mean pairwise cos 0.129238, effective rank 17.650.
