# MotifGraphSID v89 Hyperbolic Prototype-Space Attention Reverse Consensus Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3/v41 dual-geometry next-item ranking base: unit-temperature sum of:
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, v3 exact unmasked), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded via `NO_SELF_LOGIT`).
- v89 replaces the v41 full-catalog Euclidean attention reverse-consensus term with a hyperbolic prototype-space attention reverse consensus while keeping both v3 ranking CE terms unchanged at unit weight.

## Mechanism Change (one hypothesis)

- For each batch anchor $i\in A$, let $P=9885$ be the valid prototype catalog (global item ids) and $\operatorname{self}(i)$ the prototype column whose item id equals anchor $i$, masked to `NO_SELF_LOGIT` ($-10^4$).
- Stable origin exponential map / tangent-chart Lorentz distance (curvature $c=1$, Lorentz hyperboloid):
  $$\operatorname{exp}_0(v)=\left(\cosh\|v\|,\ \sinh\|v\|\,\frac{v}{\|v\|}\right),$$
  $$d_{\mathrm{Lorentz}}(u,v)=
    2\operatorname{asinh}\!\sqrt{
      \sinh^2\!\left(\frac{\|u\|-\|v\|}{2}\right)
      +\frac{1}{2}\sinh\|u\|\sinh\|v\|\,(1-\cos\theta_{uv})
      +\varepsilon^2},$$
  with $\varepsilon=10^{-6}$ (existing numerically stable `hyperbolic_distance_tangent_matrix` implementation, curvature $c=1$).
- Detached per-view teacher prototype distributions over $P$:
  - Prototypes are detached fused-unit directions $\operatorname{sg}(z_j^{\mathrm{fused}})$ for $j\in P$.
  - For each view $v$, detached view directions are scored against detached prototypes by
    $$\ell_{i,v,j}=-\operatorname{sg}\!\left[d_{\mathrm{Lorentz}}\!\left(
      \operatorname{sg}(z_{i,v}^{\mathrm{dir}}),\,\operatorname{sg}(z_j^{\mathrm{fused}})
    \right)\right],\qquad
    \ell_{i,v,\operatorname{self}(i)}=\text{NO\_SELF\_LOGIT}$$
  - Per-view prototype probabilities: $p_{i,v}=\operatorname{softmax}_j(\ell_{i,v,j})$ over $P$.
  - Attention-weighted teacher prototype distribution:
    $$p_i^{\mathrm{proto}}=\sum_v
      \frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}\,p_{i,v}.$$
- Live student prototype distribution over the same $P$:
  - Live fused anchor directions scored against the same detached fused-unit prototypes:
    $$\ell_{i,j}^{\mathrm{student}}=
      -d_{\mathrm{Lorentz}}\!\left(z_i^{\mathrm{fused}},\,\operatorname{sg}(z_j^{\mathrm{fused}})\right),
      \qquad \ell_{i,\operatorname{self}(i)}^{\mathrm{student}}=\text{NO\_SELF\_LOGIT}.$$
  - $q_i^{\mathrm{proto}}=\operatorname{softmax}_j(\ell_{i,j}^{\mathrm{student}})$ over $P$.
- Hyperbolic prototype-space reverse consensus:
  $$L_{\text{proto-attn-rev}}=
    \frac{1}{|A|}\sum_{i\in A}
    \operatorname{KL}\!\left(p_i^{\mathrm{proto}}\|q_i^{\mathrm{proto}}\right).$$
- Total ranking loss:
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{proto-attn-rev}}.$$
  Fixed consistency weight 1.0; no confidence weighting, no v87/v88 self-exclusion changes to main full-catalog CE, no v82/v84/v85 support/cross terms; no new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; `hyperbolic_prototype_space_attention_reverse_consensus_consistency_loss` computes detached per-view Lorentz prototype softmaxes from detached view directions and detached fused prototypes, averages them with detached normalized attention weights to obtain $p_i^{\mathrm{proto}}$, computes the live fused anchor Lorentz prototype softmax $q_i^{\mathrm{proto}}$ against the same detached prototypes, and returns batch-mean KL; `stop_gradient_prototype_hyperbolic_logits` remains the prototype CE term.
- Backward: view directions, attention weights, fused prototype targets and teacher probabilities are detached in the consensus; only live fused anchor rows receive consistency gradients through their student Lorentz distances. Candidate-table weights receive zero consistency gradient (candidate table is only used by the main full-catalog Euclidean CE). Non-anchor fused rows receive zero consistency gradient. Stop-gradient prototype CE boundary remains unchanged; main full-catalog Euclidean CE remains the exact v3 unmasked term.
- Conservation/boundaries: per-view and teacher/student prototype distributions are softmaxes over the same $P=9885$ rows with the anchor self prototype column masked to `NO_SELF_LOGIT`; teacher probabilities sum to 1 (up to numerical precision) and nonnegative; each per-anchor KL is nonnegative; batch mean KL nonnegative and finite. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking objectives (stop-gradient Lorentz prototype CE and hyperbolic prototype-space reverse consensus); RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization.

## Verification

- TDD tests written before implementation (`v89_tdd_red.txt`, 3 failed): (a) exact hyperbolic prototype-space attention reverse consensus KL formula, anchor-self prototype probability `<1e-12` in teacher, and stop-gradient boundary for `hyperbolic_prototype_space_attention_reverse_consensus_consistency_loss` (detached view/attention/prototypes, anchor-only fused gradient, zero view/attention grad); (b) training loss decreases and reports `HYPERBOLIC_PROTOTYPE_SPACE_ATTENTION_REVERSE_CONSENSUS_DUAL_GEOMETRY_MODEL`, prototype-catalog Lorentz hyperbolic space, attention-weighted probability-mean teacher, curvature 1.0, self-exclusion flag, no Euclidean full-catalog/confidence weighting/cross terms, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v89_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76-v88 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v89_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v89_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports hyperbolic prototype-space attention reverse consensus over valid prototype catalog 9,885 with detached view/attention/fused prototypes and self-excluded prototype columns, no confidence weighting and no v82/v84/v85/v88 cross/support/main-CE self-exclusion terms.
