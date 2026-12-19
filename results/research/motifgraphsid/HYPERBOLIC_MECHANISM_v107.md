# MotifGraphSID v107 Detached v41 Reverse Consensus + Fused-Anchored Lorentz Per-View Self-Distillation Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3/v41 base unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask), valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded), and v41 detached-attention full-catalog Euclidean probability-space reverse consensus to the live fused-anchor full-catalog Euclidean candidate-table student.

## Mechanism Change (one hypothesis)

- Replace v106's label-supervised per-view CE with **fused-anchor Lorentz self-distillation into each live view student** over the valid self-excluded prototype support $P=9885$.
- Teacher distribution per anchor $i$: detached fused anchor $\operatorname{sg}(z_i^{\mathrm{fused}})$ scored by curvature-$c=1$ origin tangent Lorentz distance against detached fused prototypes $\operatorname{sg}(z_j^{\mathrm{fused}})$ with anchor self column masked `NO_SELF_LOGIT`:
  $$\ell_{i,j}^{\mathrm{H,teacher}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(\operatorname{sg}(z_i^{\mathrm{fused}})),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    p_i^H=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,j}^{\mathrm{H,teacher}}\right).$$
- Per-view student distribution for each available view $v$:
  $$\ell_{i,v,j}^{\mathrm{H,student}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad
    q_{i,v}^H=\operatorname{softmax}_{j\in P,\; j\ne\mathrm{self}(i)}\!\left(\ell_{i,v,j}^{\mathrm{H,student}}\right).$$
- Uniform average over available views at fixed unit weight:
  $$\mathcal L_{\text{per-view-SD}}=\frac{1}{|\mathcal V_{\mathrm{avail}}|}\sum_{v\in\mathcal V_{\mathrm{avail}}}
    \frac{1}{|A_v|}\sum_{i\in A_v}\operatorname{KL}\!\left(\operatorname{sg}(p_i^H)\,\|\,q_{i,v}^H\right),$$
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{attn-rev}}^{\text{v41 detached}}+
    1.0\,\mathcal L_{\text{per-view-SD}}.$$
  No new tunable hyperparameter, no attention weights inside the per-view term, no labels in the per-view term, no confidence weighting or extra mixture budget.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention and unit fused directions; v41 per-view full-catalog Euclidean teacher probabilities and detached attention-weighted probability mixture are scored against the live fused-anchor Euclidean candidate-table student. The new helper computes detached fused-anchor Lorentz prototype teacher probabilities over the self-excluded valid support, then live per-view Lorentz prototype student log-probabilities against the same detached fused prototypes and self mask, averaging per-view KL over available views.
- Backward: per-view self-distillation gradients reach live view projections only; detached fused anchors, detached fused prototypes, candidate-table rows and attention weights receive zero per-view gradient; fused anchors receive zero per-view gradient. The v41 reverse-consensus term sends gradients only to live fused anchor rows; main Euclidean CE and stop-gradient Lorentz prototype CE retain original boundaries; candidate-table consistency gradient remains zero.
- Conservation/boundaries: teacher and each per-view student are probability distributions over the same self-excluded valid prototype support $P$; per-view KL is nonnegative and finite; uniform view averaging is invariant to view order and ignores invalid-view anchors. No validation/test labels are read by training. Hyperbolic geometry appears only in next-item ranking; RQ-VAE readout remains the exact pure-Huber v3 linear readout, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.

## Verification

- TDD contract tests for v107: (a) exact formula and stop-gradient boundary for `per_view_lorentz_self_distillation_loss` including masked invalid view rows, zero fused grad, live view-projection grad only on valid anchor rows, detached teacher probability reference, per-view KL uniform average; (b) training loss decreases and reports `ATTENTION_WEIGHTED_REVERSE_CONSENSUS_AND_PER_VIEW_LORENTZ_SELF_DISTILLATION_DUAL_GEOMETRY_MODEL`, v3 stop-gradient prototype CE unchanged, v41 detached attention teacher flags unchanged, `per_view_lorentz_self_distillation=True`, weight `1.0`, average `uniform_over_available_views`, `per_view_fused_teacher_detached=True`, `per_view_prototype_stop_gradient=True`, `per_view_label_supervision=False`, `per_view_attention_used=False`, `protected_v3_v41_base_unchanged=True`, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v107_hyperbolic_rq`, mechanism string and frozen target binding.
- TDD red before implementation: `3 failed in 4.75s` (`v107_tdd_red.txt`).
- Targeted mechanism tests after implementation: `2 passed, 1 deselected` (`v107_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v76-v106 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v107_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v107_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports unchanged v3/v41 base plus additive uniform-average per-view Lorentz self-distillation at fixed unit weight 1.0.
- Frozen build: target sha256 `cac9162ad620cce7032d82a023637a13f763e48ffac2ff2452ee6610d4db8d71`, content digest `b74cb2c3659390e52d8d5e0345fc4591ba982fc0cc337ce1adbc6915c07f0b79`; 500 epochs, `initial_loss=18.225578`, `final_loss=15.732204`; training top1/top5/top10 `0.052681/0.146034/0.210196`; outer-validation top1/top5/top10 `0.030950/0.077153/0.096816`; target coordinates norm 1.0, mean pairwise cosine `0.049222`, effective rank `21.214630`.
