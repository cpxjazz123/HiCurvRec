# MotifGraphSID v94 Attention-Weighted Prototype-Support Lorentz-to-Euclidean Consistency Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 dual-geometry next-item ranking base: full-catalog 9913 Euclidean CE (v3 exact unmasked) plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded via `NO_SELF_LOGIT`).
- v94 adds one directed attention-weighted prototype-support Lorentz-to-Euclidean consistency term at fixed unit weight 1.0, with no mixture weights and no additional tunable hyperparameter.

## Mechanism Change (one hypothesis)

- Teacher distribution over the valid self-excluded prototype catalog $P=9885$:
  - Detached attention weights $a_{i,v}$, detached per-view directions $z_{i,v}^{\mathrm{dir}}$, and detached fused-unit prototypes $\operatorname{sg}(z_j^{\mathrm{fused}})$ define per-view Lorentz prototype softmaxes with anchor self prototype column masked `NO_SELF_LOGIT`:
    $$\ell_{i,v,j}^{\mathrm{H}}=-\operatorname{sg}\!\left[d_{\mathrm{Lorentz}}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}}),\operatorname{sg}(z_j^{\mathrm{fused}})\right)\right],\qquad
      p_{i,v}^{\mathrm{H,P}}=\operatorname{softmax}_{j \in P,\; j \ne \mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H}}\right).$$
  - Attention-weighted teacher:
    $$p_i^{\mathrm{H,attn},P}=\sum_v\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}p_{i,v}^{\mathrm{H,P}}.$$
- Student distribution over the same $P=9885$ self-excluded support:
  - Live fused anchor $z_i^{\mathrm{fused}}$ scored against detached candidate-table probe rows $W_c^{\mathrm{proto}} = \operatorname{sg}(W_c[\text{prototype\_table\_rows}])$ under Euclidean dot-product logits with the same self prototype column masked:
    $$q_i^{\mathrm{E},P}=\operatorname{softmax}_{j \in P,\; j \ne \mathrm{self}(i)}\!\left(z_i^{\mathrm{fused}}\,\operatorname{sg}(W_c^{\mathrm{proto}})^\top\right).$$
- Directed consistency objective:
  $$L_{\text{cross}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{\mathrm{H,attn},P})\,\|\,q_i^{\mathrm{E},P}\right),$$
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{cross}}.$$

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; the cross-consistency helper computes detached attention-weighted per-view Lorentz prototype teacher probabilities with anchor self prototype column masked `NO_SELF_LOGIT` over the valid prototype support $P$, using the existing curvature-$c=1$ Lorentz hyperboloid distance with origin tangent-chart `exp_0` stable implementation (eps `1e-6`), and computes live fused anchor Euclidean prototype-support student log-probabilities against detached candidate-table probe rows with the same self mask.
- Backward: teacher probabilities, per-view directions, attention weights, fused prototypes, and candidate-table probe rows are detached; only live fused anchor rows receive consistency gradients through the live Euclidean student path. Candidate-table weights receive zero consistency gradient; view projections/attention parameters receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient. Stop-gradient prototype CE boundary remains unchanged; main full-catalog Euclidean CE remains v3 unmasked.
- Conservation/boundaries: teacher and student are probability distributions over the same self-excluded valid-prototype catalog $P=9885$ per anchor; KL is nonnegative and finite; fixed unit consistency weight 1.0, no mixture budget, no confidence weighting, no additional support/cross terms, no v88 main-CE self-exclusion change, no parameter tuning or ablation. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking objectives (stop-gradient Lorentz prototype CE and the Lorentz teacher ranking distances of cross consistency); RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent directions.

## Verification

- TDD tests written before implementation (`v94_tdd_red.txt`, 5 failed / 4 passed): (a) exact formula and stop-gradient boundary for `attention_weighted_reverse_consensus_prototype_support_lorentz_to_euclidean_consistency_loss` (anchor-only fused gradient, zero candidate/view/attention grad for detached inputs); (b) training loss decreases and reports `ATTENTION_WEIGHTED_PROTOTYPE_SUPPORT_LORENTZ_TO_EUCLIDEAN_CONSISTENCY_MODEL`, directed cross-geometry flags, unit consistency weight 1.0, prototype support 20 in synthetic test, reused-prototype-logits false, no confidence weighting, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v94_hyperbolic_rq`, mechanism string and frozen target binding.
- Targeted mechanism tests after implementation: `2 passed, 1 deselected in 34.52s` (`v94_tdd_green_targeted.txt`).
- Full candidate suite: `75 passed in 42.44s` (`v94_pytest_full.txt`).
- Additional full candidate-tree tests cover existing v3/v41/v76-v85/v93 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v94_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v94_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports single directed attention-weighted prototype-support Lorentz-to-Euclidean consistency term at fixed unit weight 1.0, with no confidence weighting, no mixture budget, and no additional v82/v84/v85 support/cross or v88 main-CE self-exclusion terms.
- Frozen build: 500 epochs, cross_geometry_support 9885, reused prototype logits false, initial loss 18.222090, final loss 16.055145, outer-validation top1 0.029575 / top5 0.075656 / top10 0.093984; target coordinates norm 1.0, mean pairwise cos 0.019876, effective rank 26.927.
