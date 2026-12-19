# MotifGraphSID v103 Attention-Weighted Bounded-Tanh Lorentz Candidate-Table Teacher to Euclidean Student Reverse Consensus Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v103 keeps the v3 dual-geometry base unchanged (full-catalog Euclidean CE v3 exact unmasked + valid-catalog stop-gradient fused-unit Lorentz prototype CE self-excluded via `NO_SELF_LOGIT`) and replaces only the v41 teacher distribution with a detached bounded-tanh radial Lorentz candidate-table prototype teacher while keeping the v41 live fused-anchor full-catalog Euclidean candidate-table student unchanged.

## Mechanism Change (one hypothesis)

- Teacher over full catalog $C=9913$, no self mask:
  - For each detached candidate-table row $W_{c,j}$ let $r_j=\|\operatorname{sg}(W_{c,j})\|_2$ and bounded tangent prototype
    $$v_j=\frac{\tanh(r_j)}{\max(r_j,10^{-12})}\operatorname{sg}(W_{c,j}),\qquad \|v_j\|_2=\tanh(r_j)<1 .$$
  - Per-view detached Lorentz logits via stable curvature $c=1$ origin exponential map `exp_0` (eps `1e-6`):
    $$\ell_{i,v,j}^{\mathrm{H,TS}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(v_j)\right),\qquad j\in C,$$
    $$p_{i,v}^{C}=\operatorname{softmax}_{j\in C}\!\left(\ell_{i,v,j}^{\mathrm{H,TS}}\right).$$
  - Detached normalized attention probability-space aggregation:
    $$w_{i,v}=\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})},\qquad
      p_i^{C}=\sum_v w_{i,v}\,p_{i,v}^{C}.$$
- Student unchanged from v41: live fused-anchor full-catalog Euclidean softmax against the detached candidate-table probe:
  $$q_i^{C}=\operatorname{softmax}_{j\in C}\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_{c,j})^\top\right).$$
- Directed consistency objective:
  $$L_{\text{attn-rev-HTS}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{C})\,\|\,q_i^{C}\right),$$
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{attn-rev-HTS}}.$$

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; the new helper computes detached bounded-tanh candidate-table prototypes from the detached candidate table, per-view detached Lorentz logits via `hyperbolic_distance_tangent_matrix` (origin `exp_0`, curvature $c=1$, eps `1e-6`) over all C=9913 rows, detached attention-weighted probability mean teacher, and live fused-anchor full-catalog Euclidean student logits against the same detached candidate-table probe.
- Backward: teacher probabilities, per-view directions, attention weights and candidate-table probe rows are detached; only live fused anchor rows receive consistency gradients through the live Euclidean student path. Candidate-table weights receive zero consistency gradient (trained by Euclidean CE and original weight decay only); view projections and attention parameters receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient. The stop-gradient prototype CE boundary remains unchanged; the main full-catalog Euclidean CE remains v3 exact unmasked.
- Conservation/boundaries: teacher and student are probability distributions over the same full catalog $C=9913$ per anchor; bounded prototypes satisfy $\|v_j\|_2<1$; KL is nonnegative and finite; fixed unit consistency weight 1.0, no mixture budget, no confidence weighting, no additional support/cross terms, no v88 main-CE self-exclusion change, no parameter tuning or ablation. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking through the unchanged stop-gradient Lorentz prototype CE and the live teacher path; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent directions.

## Verification

- Contract tests were authored before the helper/trainer implementation: (a) exact formula and stop-gradient boundary for `attention_weighted_reverse_consensus_lorentz_tanh_teacher_euclidean_student_loss` (bounded prototypes in detached teacher, anchor-only fused gradient, zero view/attention/candidate-table grad); (b) training loss decreases and reports `ATTENTION_WEIGHTED_LORENTZ_TANH_TEACHER_EUCLIDEAN_STUDENT_REVERSE_CONSENSUS_MODEL`, v3 stop-gradient prototype CE unchanged (`stop_gradient_prototypes=True`, `prototype_weight=1.0`), directed cross-geometry flags (direction, space, detached table/prototype/teacher, reused prototype logits false), teacher geometry bounded-tanh Lorentz candidate table, student geometry Euclidean full-catalog candidate table, unit consistency weight 1.0, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v103_hyperbolic_rq`, mechanism string and frozen target binding.
- Targeted mechanism tests after implementation: `2 passed, 1 deselected in 35.37s` (`v103_tdd_green_targeted.txt`).
- Full candidate-tree suite: `93 passed in 32.60s` (`v103_pytest_full.txt`), covering existing v3/v41/v76-v85/v97-v102 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v103_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v103_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports unchanged v3 dual-geometry CE base plus single directed attention-weighted bounded-tanh Lorentz candidate-table teacher to live Euclidean student consistency term at fixed unit weight 1.0 with no mixture budget, no confidence weighting, and no additional support/cross or v88 main-CE self-exclusion terms.
