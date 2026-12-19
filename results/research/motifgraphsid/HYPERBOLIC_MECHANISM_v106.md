# MotifGraphSID v106 Detached v41 Reverse Consensus + Per-View Lorentz Prototype Label CE Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3/v41 base unchanged: full-catalog 9913 Euclidean CE (`v3_faithful_euclidean_logits`, no self mask), valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (`NO_SELF_LOGIT`, self-excluded), and v41 detached-attention full-catalog Euclidean probability-space reverse consensus to the live fused-anchor full-catalog Euclidean candidate-table student.
- Adds one direct **per-view Lorentz prototype label cross-entropy** term averaged uniformly over available motif views at fixed unit weight 1.0.

## Mechanism Change (one hypothesis)

- For each available view $v$ and batch anchor $i$, use the live view direction $z_{i,v}^{\mathrm{dir}}$ scored by stable curvature-$c=1$ origin tangent-chart Lorentz distance against detached stop-gradient fused prototypes over the valid self-excluded prototype support $P=9885$:
  $$\ell_{i,v,j}^{\mathrm{view}}=-d_{\mathrm{Lorentz}}\!\left(\operatorname{exp}_0(z_{i,v}^{\mathrm{dir}}),\operatorname{exp}_0(\operatorname{sg}(z_j^{\mathrm{fused}}))\right),\qquad j\in P,\; j\ne\mathrm{self}(i),$$
  with anchor self prototype column masked to `NO_SELF_LOGIT`.
- Per-view label cross-entropy against the target prototype index $y_i$:
  $$L_v=\frac{1}{|A_v|}\sum_{i\in A_v}\operatorname{CE}\!\left(\ell_{i,v,\cdot}^{\mathrm{view}},\; y_i\right),$$
  where $A_v$ is the set of anchors with a valid view $v$ mask.
- Uniform average over available views at fixed unit weight:
  $$\mathcal L_{\text{per-view-L}}=\frac{1}{|\mathcal V_{\mathrm{avail}}|}\sum_{v\in\mathcal V_{\mathrm{avail}}}L_v,$$
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{attn-rev}}^{\text{v41 detached}}+
    1.0\,\mathcal L_{\text{per-view-L}}.$$
  No new tunable hyperparameter, no attention weights inside the per-view term, no confidence weighting or additional mixture budget.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` gives unit per-view directions, masked attention and unit fused directions; the v41 helper computes detached per-view full-catalog Euclidean probabilities and detached normalized attention-weighted teacher probabilities against the detached candidate table probe, then KL to the live fused-anchor Euclidean student. The new helper selects anchors with valid view masks, computes live view-anchor to detached fused-prototype Lorentz distance logits via `hyperbolic_distance_tangent_matrix` (curvature $c=1$ origin `exp_0`, self prototype masked), and averages per-view cross-entropies over available views.
- Backward: the per-view term sends gradients only to live view projections through `view_directions`; detached fused prototypes receive zero per-view gradient, candidate-table rows receive zero consistency/per-view gradient, attention weights receive zero per-view gradient, and fused anchor rows receive zero per-view gradient. The v41 reverse-consensus term sends gradients only to live fused anchor rows; the main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE keep their original boundaries.
- Conservation/boundaries: every per-view CE is a finite nonnegative cross-entropy over the same self-excluded prototype support $P$; uniform view averaging is invariant to view order and ignores invalid-view anchors. No validation/test labels are read by training; the builder uses only held-out training events and prefix graphs. Hyperbolic geometry appears only in next-item ranking (stop-gradient prototype CE, per-view Lorentz label CE, and v41 Euclidean reverse consensus on the shared fused path); RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates.

## Verification

- TDD contract tests for v106: (a) exact formula and stop-gradient boundary for `per_view_lorentz_prototype_label_ce_loss` including masked invalid view rows, zero fused/candidate grad, live view-projection grad only on valid anchor rows, per-view CE uniform average; (b) training loss decreases and reports `ATTENTION_WEIGHTED_REVERSE_CONSENSUS_AND_PER_VIEW_LORENTZ_PROTOTYPE_LABEL_CE_DUAL_GEOMETRY_MODEL`, v3 stop-gradient prototype CE unchanged, v41 detached attention teacher flags unchanged, `per_view_lorentz_prototype_label_ce=True`, weight `1.0`, average `uniform_over_available_views`, `per_view_prototype_stop_gradient=True`, `per_view_attention_used=False`, `protected_v3_v41_base_unchanged=True`, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v106_hyperbolic_rq`, mechanism string and frozen target binding.
- TDD red before implementation: `3 failed in 4.72s` (`v106_tdd_red.txt`).
- Targeted mechanism tests after implementation: `2 passed, 1 deselected` (`v106_tdd_green_targeted.txt`).
- Full candidate-tree suite covers existing v3/v41/v76-v105 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one frozen formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v106_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v106_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports unchanged v3/v41 base plus additive uniform-average per-view Lorentz prototype label CE at fixed unit weight 1.0.
- Frozen build: target sha256 `07fb592c03c09cf605b4769da5cf2a07d85f1b16dceb2c5edd7b4aab057f56aa`, content digest `33104f252430c0b18c7e2fb7e87c6294c54ae1f2d423bf84eea7652ed29610c0`; 500 epochs, `initial_loss=27.329226`, `final_loss=24.530952`; training top1/top5/top10 `0.038651/0.112315/0.150522`; outer-validation top1/top5/top10 `0.026419/0.075495/0.098030`; target coordinates norm 1.0, mean pairwise cosine `0.149834`, effective rank `12.405906`.
