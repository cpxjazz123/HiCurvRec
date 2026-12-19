# MotifGraphSID v102 Attention-Weighted Reverse Consensus + Label-Supervised Bounded-Tanh Lorentz Candidate-Table CE Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v102 keeps the v3 full-catalog Euclidean CE (v3 exact unmasked) and the v41 attention-weighted probability-space full-catalog Euclidean reverse consensus term, and replaces the old stop-gradient fused-prototype Lorentz CE with a **label-supervised bounded-tanh radial candidate-table Lorentz CE** over the full catalog $C=9913$.

## Mechanism Change (one hypothesis)

- Euclidean next-item ranking CE (v3 exact):
  $$\mathcal L_{\text{CE,euclid,full}}=\operatorname{CE}\!\left(z_i^{\mathrm{fused}}W_c^\top,\; y_i^{\mathrm{full}}\right)$$
  over full catalog $C=9913$, no self mask.
- v41 attention-weighted probability-space full-catalog Euclidean reverse consensus (unchanged, unit weight 1.0):
  - detached per-view probabilities $p_{i,v}^{C}=\operatorname{softmax}_{j\in C}(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_{c,j})^\top)$;
  - detached normalized attention-weighted teacher $p_i^{C}=\sum_v w_{i,v}p_{i,v}^{C}$;
  - live fused-anchor full-catalog Euclidean student $q_i^{C}=\operatorname{softmax}_{j\in C}(z_i^{\mathrm{fused}}\operatorname{sg}(W_{c,j})^\top)$;
  - $\mathcal L_{\text{attn-rev}}=\frac{1}{|A|}\sum_i\operatorname{KL}(\operatorname{sg}(p_i^C)\|q_i^C)$.
  - Teacher probabilities/views/attention/candidate-table probe remain detached; consistency gradients reach only live fused anchor rows; candidate-table consistency gradient is zero.
- New hyperbolic label-supervised ranking head replacing the old stop-gradient fused-prototype CE:
  - For each **live** candidate-table row $W_{c,j}$, let $r_j=\|W_{c,j}\|_2$ and define the bounded radial tangent prototype
    $$v_j=\frac{\tanh(r_j)}{\max(r_j,10^{-12})}W_{c,j},\qquad \|v_j\|_2=\tanh(r_j)<1 .$$
  - Compute full-catalog hyperbolic logits (no self mask, full-catalog label index) using the stable curvature $c=1$ Lorentz origin exponential map `exp_0` (eps `1e-6`):
    $$\ell_{i,j}^{\mathrm{H,CT}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_i^{\mathrm{fused}}),\operatorname{exp}_0(v_j)\right),\qquad j\in C,$$
    $$\mathcal L_{\text{CE,H,CT}}=\operatorname{CE}\!\left(\ell_{i,\cdot}^{\mathrm{H,CT}},\;y_i^{\mathrm{full}}\right).$$
  - Both live fused anchors and live candidate-table rows receive gradients through this label-supervised next-item CE; the bounded radial map limits candidate prototype norms to $(0,1)$.
- Total ranking loss:
  $$\mathcal L=\mathcal L_{\text{CE,euclid,full}}+\mathcal L_{\text{CE,H,CT}}+1.0\,\mathcal L_{\text{attn-rev}}.$$
  The old stop-gradient prototype CE is removed (zero weight), not added; no extra mixture budget, no confidence weighting, no new tunable hyperparameter.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; the Euclidean CE and label-supervised bounded-tanh Lorentz candidate-table CE use the live fused anchors and live candidate-table rows, while the v41 reverse-consensus helper computes its detached probability-space teacher from detached views and detached candidate-table probe and its live fused-anchor Euclidean student.
- Backward: the label-supervised Lorentz CE gradients flow into live fused anchors and live candidate-table rows (ranking-only parameters); the Euclidean CE gradients flow into live fused anchors and candidate table; the v41 reverse consensus gradients reach only live fused anchor rows (teacher/views/attention/candidate-table probe detached). The old stop-gradient prototype CE path is removed. No hyperbolic coordinate is used to supervise or alter the frozen RQ-VAE readout, hard quantization, SID layers, or collapse objective; the exported target remains raw unit fused tangent directions.
- Conservation/boundaries: Euclidean CE and label-supervised Lorentz CE are deterministic next-item cross-entropies over the same full catalog $C=9913$; bounded prototypes satisfy $\|v_j\|_2<1$, keeping `exp_0` finite; the v41 consistency KL is nonnegative and finite; fixed unit weights 1.0 for all three terms; no validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking. RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent directions.

## Verification

- TDD tests written before implementation (`v102_tdd_red.txt`, 5 failed / 4 passed): (a) exact logits formula and live gradient boundary for `bounded_tanh_radial_lorentz_candidate_table_logits` (bounded prototypes norm < 1, anchor-only fused rows nonzero, live candidate-table gradient nonzero); (b) training loss decreases and reports `BOUNDED_TANH_RADIAL_LORENTZ_CANDIDATE_TABLE_LABEL_CE_MODEL`, `lorentz_label_ce=True`, `lorentz_label_ce_weight=1.0`, full-catalog support, self-exclusion false, live bounded-tanh candidate prototypes, old stop-gradient prototype CE removed (`stop_gradient_prototypes=False`, `prototype_weight=0.0`), v41 reverse consensus unit weight/flags, no cross-geometry term, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v102_hyperbolic_rq`, mechanism string and frozen target binding.
- Targeted mechanism tests after implementation: `2 passed, 1 deselected in 5.88s` (`v102_tdd_green_targeted.txt`).
- Additional full candidate-tree tests cover existing v3/v41/v76-v85/v98-v101 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v102_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v102_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports v3 Euclidean CE + v41 attention-weighted reverse consensus + label-supervised bounded-tanh Lorentz candidate-table CE at unit weights 1.0, old stop-gradient prototype CE removed, no confidence weighting, and no additional support/cross or v88 main-CE self-exclusion terms.
