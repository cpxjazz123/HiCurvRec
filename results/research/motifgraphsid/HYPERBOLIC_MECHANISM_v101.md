# MotifGraphSID v101 Attention-Weighted Bounded-Tanh Radial Lorentz Candidate-Table Reverse Consensus Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 dual-geometry next-item ranking base: full-catalog 9913 Euclidean CE v3 exact unmasked plus valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded via `NO_SELF_LOGIT`).
- v101 keeps the v41 probability-space attention-weighted full-catalog Euclidean teacher and replaces only the v100 raw unnormalized candidate-table student with a live fused-anchor Lorentz student over detached candidate-table rows mapped through a bounded learned radial tangent chart at fixed unit weight 1.0, no mixture budget, and no new tunable hyperparameter.

## Mechanism Change (one hypothesis)

- Teacher over the full catalog $C=9913$, no self mask (unchanged from v41):
  - Detached per-view Euclidean softmax distributions from detached view directions against the detached candidate table probe:
    $$p_{i,v}^{C}=\operatorname{softmax}_{j\in C}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_{c,j})^\top\right).$$
  - Detached normalized attention-weighted probability-space mean:
    $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
      p_i^{C}=\sum_v w_{i,v}\,p_{i,v}^{C}.$$
- Student over the same full catalog $C=9913$:
  - For each detached candidate-table row $W_{c,j}$ let $r_j=\|\operatorname{sg}(W_{c,j})\|_2$ and define a bounded tangent prototype
    $$v_j=\frac{\tanh(r_j)}{\max(r_j,10^{-12})}\operatorname{sg}(W_{c,j}),\qquad
      \|v_j\|_2=\tanh(r_j)<1 .$$
    The bounded radial map preserves the learned candidate norm as a radial coordinate while preventing unbounded tangent norm growth under `exp_0`.
  - Live fused anchor $z_i^{\mathrm{fused}}$ and detached bounded prototypes $v_j$ produce Lorentz distance logits via the stable curvature $c=1$ Lorentz origin exponential map `exp_0` (eps `1e-6`):
    $$\ell_{i,j}^{\mathrm{H,CT,tanh}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(v_j)\right),\qquad
      q_i^{C,\mathrm{H,tanh}}=\operatorname{softmax}_{j\in C}\!\left(\ell_{i,j}^{\mathrm{H,CT,tanh}}\right).$$
- Directed consistency objective:
  $$L_{\text{attn-rev-HCT,tanh}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{C})\,\|\,q_i^{C,\mathrm{H,tanh}}\right),$$
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{attn-rev-HCT,tanh}}.$$

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; the new helper computes the v41 detached probability-space attention-weighted full-catalog Euclidean teacher, maps detached candidate-table rows through the bounded radial map $v_j=(\tanh(r_j)/\max(r_j,10^{-12}))W_j$ (with $\|v_j\|<1$), and computes live fused-anchor Lorentz distance student logits over all catalog rows via `hyperbolic_distance_tangent_matrix` (origin exponential map, curvature $c=1$, eps `1e-6`).
- Backward: teacher probabilities, per-view directions, attention weights and candidate-table probe rows are detached; only live fused anchor rows receive consistency gradients through the live Lorentz student path. Candidate-table weights receive zero consistency gradient (trained by Euclidean CE and original weight decay only); view projections and attention parameters receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient. The stop-gradient prototype CE boundary remains unchanged; the main full-catalog Euclidean CE remains v3 exact unmasked.
- Conservation/boundaries: teacher and student are probability distributions over the same full catalog $C=9913$ per anchor; KL is nonnegative and finite; fixed unit consistency weight 1.0, no mixture budget, no confidence weighting, no additional support/cross terms, no v88 main-CE self-exclusion change, no parameter tuning or ablation. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking through the stop-gradient Lorentz prototype CE and the live bounded-radial Lorentz candidate-table student; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent directions.

## Verification

- TDD tests written before implementation (`v101_tdd_red.txt`, 5 failed / 4 passed): (a) exact formula and stop-gradient boundary for `attention_weighted_reverse_consensus_lorentz_tanh_candidate_table_consistency_loss` (anchor-only fused gradient, zero view/attention/candidate-table grad for detached inputs, bounded raw candidate prototype norm strictly < 1); (b) training loss decreases and reports `ATTENTION_WEIGHTED_LORENTZ_TANH_CANDIDATE_TABLE_REVERSE_CONSENSUS_MODEL`, `reverse_consensus_consistency=True`, `reverse_consensus_consistency_space="full_catalog_lorentz_tanh_candidate_table"`, teacher aggregation `attention_weighted_probability_mean`, `logit_consensus_teacher=False`, `student_geometry="lorentz_tanh_candidate_table"`, detached/not-unit-normalized/learned-radial/bounded-tanh flags, unit consistency weight 1.0, no confidence weighting, no cross-geometry term, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v101_hyperbolic_rq`, mechanism string and frozen target binding.
- Targeted mechanism tests after implementation: `2 passed, 1 deselected in 32.52s` (`v101_tdd_green_targeted.txt`).
- Additional full candidate-tree tests cover existing v3/v41/v76-v85/v98-v100 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v101_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v101_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports single directed attention-weighted Lorentz bounded-tanh candidate-table reverse consistency term at fixed unit weight 1.0 with no mixture budget, no confidence weighting, and no additional support/cross or v88 main-CE self-exclusion terms.
