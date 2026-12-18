# MotifGraphSID v53 L1-Preserving Residual Hyperbolic RQ-VAE Readout Distillation

## Motivation (v52 diagnostics)

- v41, v50 and v51 use byte-identical targets (validation top10 1485, overlap 1.0, rank 24.60), yet
  v50 (pure Lorentz readout loss) and v51 (0.5 Huber + 0.5 Lorentz full readout loss) reduce Stage3
  R@10 from 0.106168 to 0.102656 / 0.100234 and lower L1 layer hits from 16048 to 13048 / 11869.
- v52 shows the dominant degradation is at L1: L1 first-loss fraction rises 0.3522 -> 0.4733 / 0.5209;
  L1 distinct groups rise 138 -> 176 / 210 with max bucket 342 -> 485 / 447; only 30.9% / 26.1% of
  v41 same-L1-prefix pairs survive and only 59.5% / 53.3% of v41 reference-captured top-10 L1 edges
  remain captured. L2/L3 collision drops to 0.020-0.022 (vs v41 0.0335), but L1 semantic coherence
  and Stage3 R@10 are lost.
- v53 therefore preserves v41's exact Huber supervision on the full cumulative readout (which keeps
  L1/q1 gradients and target scale identical to v41) and applies hyperbolic tangent-chart geometry
  only to the **residual levels 2+3**, with the level-1 readout detached from the residual target.

## Base and frozen target

- Exact v41/v50/v51 target copy (`motifgraphsid_target_v53_hyperbolic.npz`, byte-identical):
  sha256 `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4` (effective rank 24.60,
  coverage 0.99627).
- Base mechanism/objective is v41: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported target remains v41 unit fused directions.
- RQ-VAE config frozen: 4 cards, BATCH_SIZE_PER_RANK=4096, global batch 16384, 1000 epochs, seed 42,
  STRUCTURE_ENABLED=True, STRUCTURE_WEIGHT=0.05, curvature c=1.

## Mechanism change: L1-preserving residual hyperbolic readout loss

- RQ-VAE outputs per-level quantized parts `q_1, q_2, q_3` and cumulative `q = q_1 + q_2 + q_3`.
  Let `q_rest = q_2 + q_3`.
- Readout head is linear `head(x) = W x + b`; the full cumulative prediction is
  `p = head(q)` and its exact decomposition into level-1 and residual parts is:
  \[
  p_1 = \operatorname{head}(q_1) = W q_1 + b,\qquad
  p_{\mathrm{res}} = W q_{\mathrm{rest}},\qquad p = p_1 + p_{\mathrm{res}}.
  \]
- Primary readout loss: exact v41 Huber coordinate loss on the full prediction, unchanged:
  \[
  \mathcal L_{\mathrm{Huber}} = w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  \operatorname{Huber}_{\delta=1}(p_i-t_i),\qquad w=\text{STRUCTURE\_WEIGHT}=0.05.
  \]
- Auxiliary residual hyperbolic loss (new): level-1 contribution is detached from the residual target
  \[
  t_{\mathrm{res},i}=t_i-\operatorname{detach}(p_{1,i}),\qquad
  \mathcal L_{\mathrm{res\text{-}hyp}} = w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}\!\big(p_{\mathrm{res},i},\,t_{\mathrm{res},i}\big),
  \]
  with the same stable elementwise c=1 tangent-chart formula used in v50/v51:
  \[
  d_{\mathbb H,c=1}(x,y)=2\,\operatorname{asinh}\sqrt{
  \sinh^2\!\left(\frac{\|x\|-\|y\|}{2}\right)
  +\frac12\sinh\|x\|\sinh\|y\|(1-\cos(x,y))+\varepsilon^2},
  \quad \varepsilon=10^{-6}.
  \]
  The residual readout `p_res = W q_rest` excludes the bias so that `p_1 + p_res = head(q)` exactly.
- Total structure loss: `w * mean(Huber(p,t)) + w * mean(d_H(p_res, t_res))` on valid rows; both terms
  share fixed `w=STRUCTURE_WEIGHT=0.05`; no new tunable weights or learned parameters.
- Forward/backward/stop-gradient boundary:
  - target `t` frozen/detached; `p1` in `t_res` detached, so residual hyperbolic gradient reaches
    `head.weight` and `q_rest` (levels 2+3), and does **not** directly reach `q1` (level-1 codebook);
  - primary Huber term keeps v41's full gradient path through `head` and all quantized levels
    including `q1`;
  - invalid target rows masked; weight=0 or empty mask returns graph-connected zero; reconstruction/
    quantization losses and Sinkhorn assignment unchanged.

## Verification plan (TDD)

- New failing test before implementation: decomposition `p1 + p_res == head(q)` holds on random
  quantized parts; residual hyperbolic term equals `w*d_H(W(q2+q3), t-detach(head(q1)))` on valid rows;
  gradient of residual term reaches `q2/q3` and head weight but is exactly zero on `q1` (isolated via a
  standalone computation or gradient check with `q1` isolated); primary Huber remains exactly v41;
  total loss differs from pure Huber and pure Lorentz; invalid mask/zero weight returns zero.
- Wiring test asserts `residual_hyperbolic_structure_distillation_loss(` is the only active structure
  loss call.
- One formal Stage2/Stage3 run only; compare v3/v41/v38/v50/v51 via Stage4 diagnostics; no seed rerun
  or ablation.

## Frozen Target and TDD Verification
- v53 target `results/research/motifgraphsid/motifgraphsid_target_v53_hyperbolic.npz` is a
  byte-identical copy of v41/v50/v51 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- RQVae `forward(..., return_levels=True)` / `RQLayer.forward(..., return_quantized_levels=True)`
  expose per-level hard-quantized tensors without changing existing default output tuples.
- TDD test covers exact `p1 + p_res == head(q)` decomposition, residual loss equals formula,
  residual-only gradient reaches q2/q3/head.weight with zero q1 and bias gradient, and primary
  Huber gives nonzero q1 gradient. Full v53 suite: 57 passed.
