# MotifGraphSID v90 Dual-Geometry Attention Reverse Consensus Mixture Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3/v41 dual-geometry next-item ranking base: unit-temperature sum of:
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, v3 exact unmasked), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded via `NO_SELF_LOGIT`).
- v90 combines the two attention reverse-consensus geometries at fixed symmetric 0.5/0.5 unit budget (total consistency weight 1.0).

## Mechanism Change (one hypothesis)

- Component (1), v41 full-catalog Euclidean attention reverse consensus:
  - Detached per-view full-catalog Euclidean softmaxes over all 9913 candidate rows:
    $$p_{i,v}^{\mathrm{E}}=\operatorname{softmax}\!\left(
      \operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_c)^\top\right),\qquad
    p_i^{\mathrm{E}}=\sum_v\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}p_{i,v}^{\mathrm{E}}.$$
  - Live fused Euclidean student over full catalog with detached candidate-table probe:
    $$q_i^{\mathrm{E}}=\operatorname{softmax}\!\left(
      z_i^{\mathrm{fused}}\operatorname{sg}(W_c)^\top\right).$$
  - Component:
    $$L_{\text{euc-full-attn}}=
      \frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i^{\mathrm{E}}\|q_i^{\mathrm{E}}).$$
- Component (2), v89 hyperbolic prototype-space attention reverse consensus:
  - Over valid prototype catalog $P=9885$, prototypes are detached fused-unit directions $\operatorname{sg}(z_j^{\mathrm{fused}})$; anchor self prototype column is masked to `NO_SELF_LOGIT` in teacher per-view and student softmaxes.
  - Detached per-view Lorentz prototype teacher distributions:
    $$\ell_{i,v,j}^{\mathrm{H}}=
      -\operatorname{sg}\!\left[d_{\mathrm{Lorentz}}\!\left(
        \operatorname{sg}(z_{i,v}^{\mathrm{dir}}),\,\operatorname{sg}(z_j^{\mathrm{fused}})
      \right)\right],\qquad
      p_{i,v}^{\mathrm{H}}=\operatorname{softmax}_j(\ell_{i,v,j}^{\mathrm{H}})$$
    $$p_i^{\mathrm{H}}=\sum_v\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}p_{i,v}^{\mathrm{H}}.$$
  - Live fused anchor Lorentz prototype student:
    $$\ell_{i,j}^{\mathrm{H,student}}=
      -d_{\mathrm{Lorentz}}\!\left(z_i^{\mathrm{fused}},\,\operatorname{sg}(z_j^{\mathrm{fused}})\right),
      \qquad q_i^{\mathrm{H}}=\operatorname{softmax}_j(\ell_{i,j}^{\mathrm{H,student}}).$$
  - Component:
    $$L_{\text{hyper-proto-attn}}=
      \frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i^{\mathrm{H}}\|q_i^{\mathrm{H}}).$$
- Fixed symmetric unit-budget mixture (total consistency weight 1.0):
  $$L_{\text{dual-attn}}=
    0.5\,L_{\text{euc-full-attn}}+
    0.5\,L_{\text{hyper-proto-attn}}.$$
- Total ranking loss:
  $$\mathcal L_{\text{fusion}}=
    \mathcal L_{\text{CE,euclid,full}}+
    \mathcal L_{\text{CE,prototype,Lorentz}}+
    1.0\,L_{\text{dual-attn}}.$$
  Curvature $c=1$ Lorentz hyperboloid with stable origin tangent-chart `exp_0` distance (eps `1e-6`); no confidence weighting, no v82/v84/v85 cross/support terms, no v87/v88 main-CE self-exclusion changes; fixed weights 0.5 and 0.5 sum to 1.0; no new tunable hyperparameter, no ablation, no seed rerun.

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` computes unit per-view directions, masked attention weights and unit fused directions; component (1) computes detached Euclidean teacher probabilities and live fused Euclidean student log-probabilities against detached candidate-table probe; component (2) computes detached Lorentz prototype teacher probabilities over $P$ and live fused anchor Lorentz prototype student log-probabilities against detached fused prototypes; `dual_geometry_attention_reverse_consensus_mixture_loss` returns `0.5 * euclid + 0.5 * hyper`; prototype CE still uses `stop_gradient_prototype_hyperbolic_logits`.
- Backward: in both components teacher probabilities, view directions, attention weights and candidate/prototype probes are detached; only live fused anchor rows receive consistency gradients (component 1 through live fused Euclidean logits against detached table; component 2 through live fused anchor Lorentz distances to detached prototypes). Candidate-table weights receive zero consistency gradient from both components. Non-anchor fused rows receive zero consistency gradient. Stop-gradient prototype CE boundary remains unchanged; main full-catalog Euclidean CE remains v3 unmasked.
- Conservation/boundaries: component (1) teacher/student are probability distributions over the same 9913 full-catalog rows; component (2) teacher/student are probability distributions over the same $P=9885$ prototype catalog with anchor self column masked `NO_SELF_LOGIT`; both KLs are nonnegative and finite; mixture weights are exactly 0.5/0.5 and sum to 1.0. No validation/test labels are used in training. Hyperbolic geometry appears only in next-item ranking objectives (stop-gradient Lorentz prototype CE and hyperbolic prototype-space reverse consensus); RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization.

## Verification

- TDD tests written before implementation (`v90_tdd_red.txt`, 3 failed): (a) exact 0.5/0.5 mixture formula equal to component helpers and stop-gradient boundary for `dual_geometry_attention_reverse_consensus_mixture_loss` (anchor-only fused gradient, zero candidate/view/attention grad for detached inputs); (b) training loss decreases and reports `DUAL_GEOMETRY_ATTENTION_REVERSE_CONSENSUS_MIXTURE_DUAL_GEOMETRY_MODEL`, both component flags, 0.5/0.5 weights, total consistency budget 1.0, Lorentz curvature 1.0, prototype self-exclusion, no confidence/cross terms, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v90_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76-v85/v90 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v90_hyperbolic.npz`; sha256/digest recorded in `motifgraphsid_target_v90_hyperbolic_stats.json` and bound in `motifgraphsid.py` after the frozen build.
- 24,772 training events, 9,913 full catalog / 9,885 valid prototypes, valid coverage 9,885/9,922; trainer reports fixed 0.5/0.5 mixture of full-catalog Euclidean attention reverse consensus and hyperbolic prototype-space attention reverse consensus, with total consistency weight 1.0, no confidence weighting and no v82/v84/v85/v87/v88 cross/support/main-CE self-exclusion terms.
