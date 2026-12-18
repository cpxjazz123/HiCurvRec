# MotifGraphSID v83 Dual-Consistency Unit-Budget Equal Mixture Target

## Base

- Four-node motif views (P4, K1,3, C4) from prefix-graph diffusion, truncated SVD (`VIEW_DIM=32`), masked per-item attention `ViewFusion` producing unit-norm fused directions; the builder exports the raw fused unit directions as the fixed tangent-space readout target.
- Full catalog 9913 (v3 exact), valid prototype catalog 9885, 24,772 training events (38 dropped), candidate table weight decay 0.1.
- v3 exact dual-geometry next-item ranking base: unit-temperature sum of
  1. full-catalog 9913 Euclidean CE (`z_i^fused @ W_c^T`, no self mask), and
  2. valid-catalog 9885 stop-gradient fused-unit Lorentz prototype CE (self-excluded).

## Mechanism Change (one hypothesis)

- Combine the two ranking-only consistency mechanisms with a fixed symmetric equal mixture and a single unit consistency budget.
- Component 1 — v41 attention-weighted Euclidean reverse-consensus on the full catalog:
  $$p_i^{\text{views}}=\sum_{v=1}^{V}\frac{\operatorname{sg}(a_{i,v})}{\sum_{v'}\operatorname{sg}(a_{i,v'})}\operatorname{softmax}\!\left(\operatorname{sg}(z_{i,v}^{\mathrm{dir}})\operatorname{sg}(W_c)^\top\right),$$
  $$q_i^{\text{E}}=\operatorname{softmax}\!\left(z_i^{\mathrm{fused}}\operatorname{sg}(W_c)^\top\right), \qquad
    L_{\text{attn-rev}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}(p_i^{\text{views}}\|q_i^{\text{E}}).$$
- Component 2 — v82 reverse detached-table Euclidean-to-Lorentz consistency on the self-excluded 9885 valid prototype support $P$:
  $$p_i^{E}=\operatorname{softmax}\!\left(\operatorname{sg}(z_i^{\mathrm{fused}})\operatorname{sg}(W_c[P])^\top\right),\qquad
    p_i^{H}=\operatorname{softmax}\!\left(-d_H\!\left(z_i^{\mathrm{fused}},\operatorname{sg}(z_P^{\mathrm{fused}})\right)\right),$$
  $$L_{\text{cross-rev}}=\frac{1}{|A|}\sum_{i\in A}\operatorname{KL}\!\left(\operatorname{sg}(p_i^{E})\,\|\,p_i^{H}\right),$$
  where $d_H$ is the stable $c=1$ Lorentz tangent-chart distance implemented by `hyperbolic_distance_tangent_matrix` (`exp_0` / `log_0`, curvature $c=1$).
- Total ranking loss with fixed equal 0.5/0.5 mixing and total budget 1.0:
  $$\mathcal L_{\text{fusion}} =
    \mathcal L_{\text{CE,euclid}} +
    \mathcal L_{\text{CE,prototype}} +
    1.0\left(0.5\,\mathcal L_{\text{attn-rev}} + 0.5\,\mathcal L_{\text{cross-rev}}\right).$$
  The 0.5/0.5 weights are a fixed symmetric convex combination sharing the existing single unit consistency budget (no new tunable hyperparameter, no ablation, no seed rerun).

## Forward / Backward and Stop-Gradient Boundary

- Forward: `ViewFusion.forward_with_views` computes unit per-view directions and masked attention, producing unit fused directions; `stop_gradient_prototype_hyperbolic_logits` computes detached-prototype Lorentz logits; `dual_consistency_unit_budget_mixture_loss` evaluates the v41 full-catalog attention teacher and live fused Euclidean student alongside the v82 detached-table Euclidean teacher and live fused Lorentz student. In the trainer, the already-computed stop-gradient Lorentz `p_logits` is passed as the live Lorentz student logits (only when the prototype-table support is the full prototype catalog, which holds for the 9885-item support).
- Backward: in the v41 component, attention weights, view directions and candidate-table probe are detached; only the live fused anchor Euclidean student receives gradients. In the v82 component, fused teacher anchors, candidate-table probe, teacher probabilities and prototypes are detached; only live fused anchor rows through the live Lorentz student receive gradients. Both components are convex-combined with fixed 0.5/0.5 weights; candidate-table weights receive zero consistency gradient in both; non-anchor fused rows receive zero consistency gradient. The main Euclidean CE, stop-gradient Lorentz prototype CE, and both consistency components retain their own gradients.
- Conservation/boundaries: each KL term is nonnegative and vanishes iff its live fused student matches its detached teacher distribution; the fixed 0.5/0.5 convex mixture is nonnegative and preserves a unit consistency budget. Hyperbolic geometry appears only in this motif-fusion next-item ranking objective; RQ-VAE readout remains the exact pure-Huber v3 linear readout on cumulative hard-quantized vectors, quantization remains Euclidean with Sinkhorn balancing unchanged, and the exported target is raw unit fused tangent coordinates with no hyperbolic exp/log/tangent projection into SID/quantization. No validation/test labels are used in training.

## Verification

- TDD tests written before implementation (`v83_tdd_red.txt`, 3 failed): (a) exact 0.5/0.5 mixture formula and stop-gradient boundary for `dual_consistency_unit_budget_mixture_loss` (detached attention/view/table teacher and detached cross teacher/probe/prototypes, anchor-only fused gradient, zero candidate/view/attention grad); (b) training loss decreases and reports `DUAL_CONSISTENCY_UNIT_BUDGET_EQUAL_MIXTURE_MODEL`, both component weights 0.5 with total budget 1.0, `dual_consistency_unit_budget_equal_mixture=True`, v41 and v82 component flags, same self-excluded cross support, unit-norm fused coordinates; (c) active trainer identity `TIGER_2018_motifgraphsid_v83_hyperbolic_rq`, mechanism string, and target binding.
- Additional full candidate-tree tests cover existing v3/v41/v76/v77/v78/v79/v80/v81/v82 readout, Huber, stop-gradient, math, DDP, and wiring contracts; one formal Stage2/Stage3 run; compare with v3 and v41 via Stage4 diagnostics.

## Frozen Target

- Target path `results/research/motifgraphsid/motifgraphsid_target_v83_hyperbolic.npz`; sha256 `7e4358ceb6f4ad47a61f793ee4825302c5186509a370aa05cbec16034493d50f`, digest `002326682b7501735ea4493f7543d1a8bc73e62f84e9c3081a56137b4d901a44`, bound in `motifgraphsid.py` after the frozen build.
- 24,734 training events (38 dropped), 9,913 full catalog / 9,885 valid prototypes (cross-geometry support 9,885), valid coverage 9,885/9,922; fusion loss `18.225660 -> 16.146420`, training top10 `0.21157`, outer validation top10 `0.099527`; target effective rank `21.1772`, mean pairwise cos `0.04856`, norms within `[1-1.2e-7, 1+1.2e-7]`; trainer reports both v41 and v82 consistency components with fixed 0.5/0.5 weights sharing unit budget 1.0, detaches teacher/probe/prototypes on each component, reuses stop-gradient Lorentz prototype logits as live student (`cross_geometry_reused_prototype_logits=true`).
