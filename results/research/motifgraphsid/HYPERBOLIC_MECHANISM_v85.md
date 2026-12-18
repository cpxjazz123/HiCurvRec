# MotifGraphSID v85 Dual-Support Unit-Budget Attention Reverse Consensus Mixture

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 exact dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).

## Mechanism Change (one hypothesis)

- Combine the v41 full-catalog attention-weighted Euclidean reverse consensus and the v84 prototype-support self-excluded attention reverse consensus using fixed symmetric equal 0.5/0.5 loss mixing with a single unit consistency budget.
- Component 1 — v41 full-catalog consensus:
  $$p_{i,v}^{\mathrm{full}}=\operatorname{softmax}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_c)^\top\right),\qquad
    p_i^{\mathrm{full}}=\sum_v\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}p_{i,v}^{\mathrm{full}},$$
  $$q_i^{\mathrm{full}}=\operatorname{softmax}\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_c)^\top\right),\qquad
    L_{\mathrm{attn-rev}}^{\mathrm{full}}=\frac1{|A|}\sum_{i\in A}\operatorname{KL}(p_i^{\mathrm{full}}\|q_i^{\mathrm{full}}).$$
- Component 2 — v84 valid-prototype-support self-excluded consensus on $P$ (9885 valid prototypes):
  $$p_{i,v}^{\mathrm{proto}}=\operatorname{softmax}\!\left(
    \operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_c[P])^\top\text{ with self logits masked}\right),$$
  $$p_i^{\mathrm{proto}}=\sum_v\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}p_{i,v}^{\mathrm{proto}},\qquad
    q_i^{\mathrm{proto}}=\operatorname{softmax}\!\left(
    z_i^{\mathrm{fused}}\operatorname{sg}(W_c[P])^\top\text{ with self logits masked}\right),$$
  $$L_{\mathrm{attn-rev}}^{\mathrm{proto}}=\frac1{|A|}\sum_{i\in A}\operatorname{KL}(p_i^{\mathrm{proto}}\|q_i^{\mathrm{proto}}).$$
- Total ranking loss with fixed equal 0.5/0.5 mixing and total budget 1.0:
  $$\mathcal L_{\mathrm{fusion}}=\mathcal L_{\mathrm{CE,euclid,full}}+\mathcal L_{\mathrm{CE,prototype,Lorentz}}+1.0\left(0.5\,L_{\mathrm{attn-rev}}^{\mathrm{full}}+0.5\,L_{\mathrm{attn-rev}}^{\mathrm{proto}}\right).$$
  No v82 reverse cross-geometry term. The 0.5/0.5 weights are a fixed symmetric convex combination sharing the single consistency budget (no new tunable hyperparameter, no ablation, no seed rerun).

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views(..., return_attention=True)` produces unit per-view directions, masked attention weights and unit fused directions; `stop_gradient_prototype_hyperbolic_logits` produces detached-prototype Lorentz logits; the two reverse-consensus components use detached attention/view/table teachers and live fused Euclidean students on their respective supports.
- Backward: in both attention-consensus components, teacher attention weights, view directions and candidate-table probes are detached; only live fused anchor rows in the student distributions receive consistency gradients. Candidate-table weights, view projections and attention weights receive zero consistency gradient; non-anchor fused rows receive zero consistency gradient. Main full-catalog Euclidean CE and stop-gradient Lorentz prototype CE retain their original gradients.
- Conservation/boundaries: each KL is nonnegative over its own probability simplex; the fixed 0.5/0.5 convex mixture is nonnegative and preserves unit consistency budget. Hyperbolic geometry appears only in the stop-gradient Lorentz prototype next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation/test labels are used in training.

## Verification

- TDD tests written before implementation (`v85_tdd_red.txt`, 3 failed): (a) exact dual-support 0.5/0.5 mixture formula and stop-gradient boundary for `dual_support_attention_reverse_consensus_unit_budget_mixture_loss` (detached attention/views/table teacher in both full and prototype-support components, anchor-only fused gradient, zero candidate/view/attention grad); (b) training loss decreases and reports `DUAL_SUPPORT_ATTENTION_REVERSE_CONSENSUS_UNIT_BUDGET_MODEL`, both component weights 0.5 with total budget 1.0, full-catalog and prototype-support component flags, `cross_geometry_consistency=False`, fixed consistency weight 1.0, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v85_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76-v84 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v85_hyperbolic.npz`; sha256 `6d56202ab0df4c69f9268556d06c8c7a13273201d18c7b57ab98dce871577aa1`, digest `2a493b1a95c4ba5a2e63138b841a40099548d983ef2bac2007b0530208443418`, bound in `motifgraphsid.py` after the frozen build.
- 24,734 training events (38 dropped), 9,913 full catalog / 9,885 valid prototypes (consistency prototype support 9,885), valid coverage 9,885/9,922; fusion loss `18.216214 -> 15.797517`, training top10 `0.24145`, outer validation top10 `0.096088`; target effective rank `24.6149`, mean pairwise cos `0.03633`, norms within `[1-1.2e-7, 1+1.2e-7]`; trainer reports dual-support fixed 0.5/0.5 unit-budget attention reverse consensus mixture with detached attention/view/candidate-table teachers on both components and no v82 cross-geometry term.
