# MotifGraphSID v54 Unit-Shell Angular Residual Hyperbolic RQ-VAE Readout Distillation

## Motivation (v53 result + v54 residual geometry diagnostic)

- v41, v50, v51, v53 share the byte-identical frozen target but v53's residual-level Lorentz loss
  (`p_res=W(q2+q3)`, `t_res=t-detach(head(q1))`, no normalization) left Stage3 `R@10=0.102293`
  (below v3 `0.104109`, v38 `0.104796`, v41 `0.106168`) and NDCG@10 `0.075993`.
- v54 diagnostic `V54_DIAGNOSTIC_RESIDUAL_GEOMETRY.json` shows why: v53 improved residual **angular**
  alignment (`cos(p_res,t_res) 0.3863 -> 0.4235`) and neighbor residual consistency
  (`k=10 cos(p_res, neighbor mean) 0.2642 -> 0.3108`), but predicted residual norm stayed far below
  target residual norm (`0.2575 -> 0.2801` vs `0.7776 -> 0.7960`), so unnormalized Lorentz distance
  **worsened** (`0.7217 -> 0.7257`) and its radial gradient perturbed head scale/bias
  (`0.1513 -> 0.1737`, effective rank `16.51 -> 16.01`), collapsing L1 to `100` groups (v41 `138`).
  v53's reference hierarchy still used nested lifts >1 but L1/L2 enrichment fell (`7.15/16.47` ->
  `6.91/16.02`) because L1 coarsened.
- Therefore v54 tests exactly one next axis: keep v41's full Huber supervision on the cumulative
  readout unchanged (to preserve v41 L1/q1 behavior) and replace v53's unnormalized residual Lorentz
  loss with a **unit-shell angular hyperbolic residual loss**, normalizing both residual prediction
  and residual target to the unit tangent sphere before computing the c=1 Lorentz tangent-chart
  distance. This removes the radial/norm confounding diagnosed in v53 and directly measures branch
  angular separation on the target's unit tangent shell.

## Base and frozen target

- Exact v41/v50/v51/v53 target copy `motifgraphsid_target_v54_hyperbolic.npz` (byte-identical):
  sha256 `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4` (effective rank 24.60 on the
  9922-row target, coverage 0.99627, unit norm 1.0).
- Base mechanism/objective is v41: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported target remains v41 unit fused directions.
- RQ-VAE config frozen: 4 cards, BATCH_SIZE_PER_RANK=4096, global batch 16384, 1000 epochs, seed 42,
  STRUCTURE_ENABLED=True, STRUCTURE_WEIGHT=0.05, curvature c=1, Huber delta=1, eps=1e-6.
  No config or target-builder parameter changes.

## Mechanism change: unit-shell angular residual hyperbolic readout loss

- RQ-VAE exposes per-level quantized parts `q_1, q_2, q_3` and cumulative `q = q_1 + q_2 + q_3`.
  Let `q_rest = q_2 + q_3`. Readout `head(x) = W x + b`.
- Full prediction decomposition is exact:
  \[
  p_1 = \operatorname{head}(q_1) = W q_1 + b,\qquad
  p_{\mathrm{res}} = W q_{\mathrm{rest}},\qquad p = p_1 + p_{\mathrm{res}} = \operatorname{head}(q).
  \]
- Primary readout loss is v41's exact Huber coordinate loss on the full cumulative readout, unchanged:
  \[
  \mathcal L_{\mathrm{Huber}} = w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  \operatorname{Huber}_{\delta=1}(p_i-t_i),\qquad w=\text{STRUCTURE\_WEIGHT}=0.05.
  \]
- Residual target (level-1 contribution detached):
  \[
  t_{\mathrm{res},i}=t_i-\operatorname{detach}(p_{1,i}).
  \]
- Unit-shell residual angular hyperbolic loss (new):
  \[
  \hat p_i=\frac{p_{\mathrm{res},i}}{\sqrt{\|p_{\mathrm{res},i}\|_2^2+\varepsilon^2}},
  \qquad
  \hat t_i=\frac{\operatorname{detach}(t_{\mathrm{res},i})}
  {\sqrt{\|\operatorname{detach}(t_{\mathrm{res},i})\|_2^2+\varepsilon^2}},
  \]
  \[
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i)
  =2\,\operatorname{asinh}\sqrt{
  \sinh^2\!\left(\frac{\|\hat p_i\|-\|\hat t_i\|}{2}\right)
  +\frac12\sinh\|\hat p_i\|\sinh\|\hat t_i\|\,(1-\cos(\hat p_i,\hat t_i))
  +\varepsilon^2},
  \qquad \varepsilon=10^{-6},
  \]
  \[
  \mathcal L_{\mathrm{res\text{-}unit\text{-}hyp}}
  = w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i).
  \]
  Equivalently, on the unit tangent sphere `exp_0(\hat p_i), exp_0(\hat t_i)` on the c=1 Lorentz
  hyperboloid, the same stable elementwise tangent-chart Lorentz distance is evaluated with unit norm
  inputs; no dense B×B pair matrix is materialized. The normalization removes the radial mismatch
  diagnosed in v53 and makes the residual loss invariant to positive scaling of `p_res`/`t_res`
  when `p1=0` in the linear readout.
- Total structure loss:
  \[
  \mathcal L_{\mathrm{struct}}
  = w\cdot\operatorname{mean}_{i\in\mathcal V}\operatorname{Huber}_{\delta=1}(p_i-t_i)
  + w\cdot\operatorname{mean}_{i\in\mathcal V}d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i),
  \]
  with shared fixed `w=STRUCTURE_WEIGHT=0.05`; no new tunable weights or parameters.
- Forward/backward/stop-gradient boundary:
  - target `t` frozen/detached; `p1` in `t_res` detached and `t_res` detached before normalization, so
    residual loss gradient reaches `head.weight` and (through the returned per-level tensor graph)
    residual tensors `q2/q3`, and does **not** directly reach `q1`/level-1 codebook;
  - primary Huber retains v41's full cumulative readout gradient through `head(q)` and q1/encoder;
  - invalid target rows masked; `weight=0` or empty mask returns graph-connected zero; zero residual
    prediction normalization is finite via `eps=1e-6`;
  - reconstruction/quantization losses, Sinkhorn assignment, codebook init, and target loader unchanged.
- Conservation/numeric boundaries: `d_H >= 0`, finite for zero/any finite tangent norms, `||hat p||,
  ||hat t|| <= 1`, curvature fixed 1.0, no new trainable parameters; `F.normalize(..., eps=1e-6)`
  gives dimensionless angular loss and prevents radial blow-up. On the unit tangent shell hyperbolic
  ranking is order-equivalent to angular cosine ranking (as diagnosed in v46/v49), while the stable
  c=1 Lorentz gradient remains a genuine hyperbolic geometric term.

## Verification plan (TDD)

- New failing test before implementation:
  1. exact decomposition `p1 + p_res == head(q)` holds;
  2. unit-shell residual loss equals `w * mean d_H(normalize(p_res), normalize(t-detach(head(q1))))` and
     differs from the unnormalized v53 Lorentz residual loss;
  3. residual-only gradient reaches q2/q3 and `head.weight`, has zero/no gradient on q1 and head bias;
  4. radial scale invariance: with `p1=0` (`q1=0` and zero head bias), scaling `q_rest` by 2 leaves the
     unit-shell residual loss unchanged (removing v53's radial mismatch);
  5. total loss equals `w * Huber(full) + residual_unit_shell(w)`; primary Huber gives nonzero q1
     gradient; weight=0 / empty mask / zero residual prediction are finite/zero;
  6. model `forward(..., return_levels=True)` still returns per-level tensors summing to cumulative q.
- Wiring test asserts `residual_unit_shell_hyperbolic_structure_distillation_loss(` is the only active
  structure loss call and v54 ARM/target identity.
- One formal Stage2/Stage3 run only; compare v3/v41/v38/v53 via Stage4 diagnostics; no seed rerun,
  no ablation, no parameter tuning.

## Frozen target and TDD verification

- v54 target `results/research/motifgraphsid/motifgraphsid_target_v54_hyperbolic.npz` is a
  byte-identical copy of v41/v50/v51/v53 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- TDD: new unit-shell test was red before implementation (`AttributeError: residual_unit_shell_hyperbolic_structure_distillation_loss`), then green; covers exact decomposition, unit-normalized angular formula vs unnormalized v53 Lorentz distance, q1/bias gradient isolation, radial scale invariance with `p1=0`, total `Huber + residual` formula, zero weight/empty mask/zero prediction finiteness, and model `return_levels=True` output. Full v54 suite: 57 passed.
