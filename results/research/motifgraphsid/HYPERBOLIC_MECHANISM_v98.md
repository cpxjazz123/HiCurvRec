# MotifGraphSID v98 Attention-Weighted Full-Catalog Euclidean Logit-Consensus Reverse Consistency Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 dual-geometry next-item ranking base: full-catalog 9913 Euclidean CE v3 exact unmasked plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded via `NO_SELF_LOGIT`).
- v98 replaces v41's probability-space attention-weighted reverse consensus teacher with one directed attention-weighted full-catalog Euclidean logit-consensus teacher at fixed unit weight 1.0, no mixture weights, and no new tunable hyperparameter.

## Mechanism Change (one hypothesis)

- Teacher over the full catalog $C=9913$, no self mask (matching v3/v41):
  - Per-view detached Euclidean logits from detached view directions against the detached candidate table probe:
    $$l_{i,v,j}=\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_{c,j})^\top,\qquad j\in C.$$
  - Detached normalized attention weights and logit-space consensus aggregation:
    $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
      \bar{\ell}_{i,j}=\sum_v w_{i,v}\,l_{i,v,j}.$$
  - One softmax over the full catalog:
    $$p_i^{\mathrm{E,attn\text{-}logit},C}=\operatorname{softmax}_{j\in C}\!\left(\bar{\ell}_{i,j}\right).$$
- Student over the same full catalog $C=9913$:
  - Live fused anchor scored against the same detached candidate-table probe:
    $$\ell_{i,j}^{\mathrm{E,student}}=z_i^{\mathrm{fused}}\operatorname{sg}(W_{c,j})^\top,\qquad
      q_i^{\mathrm{E},C}=\operatorname{softmax}_{j\in C}\!\left(\ell_{i,j}^{\mathrm{E,student}}\right).$$
- Directed consistency objective:
  $$L_{\text{attn-rev-logit}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{\mathrm{E,attn\text{-}logit},C})\,\|\,q_i^{\mathrm{E},C}\right),$$
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{attn-rev-logit}}.$$

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; the new helper computes detached per-view full-catalog Euclidean logits against detached candidate-table probe rows, aggregates them with detached normalized attention weights in logit space before one softmax teacher, and scores live fused anchor full-catalog Euclidean student logits against the same detached candidate-table probe.
- Backward: teacher probabilities, per-view directions, attention weights and candidate-table probe rows are detached; only live fused anchor rows receive consistency gradients through the live full-catalog Euclidean student path. Candidate-table weights receive zero consistency gradient (trained by Euclidean CE and original weight decay only); view projections and attention parameters receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient. The stop-gradient prototype CE boundary remains unchanged; the main full-catalog Euclidean CE remains v3 exact unmasked.
- Conservation/boundaries: teacher and student are probability distributions over the same full catalog $C=9913$ per anchor; KL is nonnegative and finite; fixed unit consistency weight 1.0, no mixture budget, no confidence weighting, no additional support/cross terms, no v88 main-CE self-exclusion change, no parameter tuning or ablation. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking through the stop-gradient Lorentz prototype CE; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent directions.

## Verification

- TDD tests written before implementation (`v98_tdd_red.txt`, 5 failed / 4 passed): (a) exact formula and stop-gradient boundary for `attention_weighted_logit_consensus_full_catalog_euclidean_consistency_loss` (anchor-only fused gradient, zero view/attention/candidate-table grad for detached inputs); (b) training loss decreases and reports `ATTENTION_WEIGHTED_LOGIT_CONSENSUS_FULL_CATALOG_EUCLIDEAN_CONSISTENCY_MODEL`, `reverse_consensus_consistency=True`, `reverse_consensus_consistency_space="full_catalog_euclidean_logits"`, teacher aggregation `attention_weighted_logit_consensus`, logit-consensus teacher flags, no self-exclusion Euclidean, unit consistency weight 1.0, no confidence weighting, no cross-geometry term, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v98_hyperbolic_rq`, mechanism string and frozen target binding.
- Targeted mechanism tests after implementation: `2 passed, 1 deselected in 39.26s` (`v98_tdd_green_targeted.txt`).
- Additional full candidate-tree tests cover existing v3/v41/v76-v85/v97 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v98_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v98_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports single directed attention-weighted full-catalog Euclidean logit-consensus reverse consistency term at fixed unit weight 1.0 with no mixture budget, no confidence weighting, and no additional support/cross or v88 main-CE self-exclusion terms.
