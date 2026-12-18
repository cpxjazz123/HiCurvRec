# MotifGraphSID v55 Full-Readout Unit-Shell Angular Hyperbolic RQ-VAE Readout Distillation

## Motivation (v54 result + stage4/diagnostic evidence)

- v54 (unit-shell angular **residual** hyperbolic loss, levels 2+3 only, with exact v41 Huber
  full-readout primary loss unchanged) is the second-best R@10 candidate overall: Stage3
  `R@5=0.084127`, `R@10=0.105482`, `NDCG@5=0.070317`, `NDCG@10=0.077184`, beating v3 all four
  (`R@10 +0.137pp`), beating `beh_rq`/`base_rq`/v53 all four and beating v38 on `R@10` (`+0.069pp`).
  Its Stage2 quantization diagnostics were clean (`quant_error=0.094341` inside `0.035-0.100`,
  `effective_rank=7.139` inside limit `8.0`; no warnings) and Stage3 layer hits were the highest
  among evaluated arms (`L1=22887`, `L2=5935`, `L3=3406`, `full=2613`, close to v41 `2630`).
- v54 still trails v41 on all four Stage3 metrics (`R@10 -0.069pp`, `NDCG@10 -0.074pp`), while v41
  remains best R@5/R@10 and v38 best NDCG. v54's unit-sphere normalization removed the radial
  norm mismatch diagnosed in v53 (`V54_DIAGNOSTIC_RESIDUAL_GEOMETRY.json`: v41/v53 residual norm
  `0.2575/0.2801` vs target residual `0.7776/0.7960`; unnormalized Lorentz distance worsened
  `0.7217 -> 0.7257`).
- v55 tests the complementary single axis: keep the frozen target, v41 primary Huber full-readout
  supervision, and all RQ-VAE config unchanged, but apply unit-shell angular hyperbolic supervision
  to the **full cumulative readout** `p = head(q)` against the frozen unit target `t` instead of only
  residual levels 2+3. This directly implements the paper's tangent-chart readout supervision with a
  scale-invariant angular geometry on the full semantic readout, removing radial-magnitude
  confounding while preserving v41 Huber coordinate/scale supervision.

## Base and frozen target

- Frozen target `motifgraphsid_target_v55_hyperbolic.npz` is a byte-identical copy of the
  v41/v50/v51/v53/v54 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`,
  unit-norm `1.0`, coverage `0.99627`, effective rank `24.60` on the 9,922-row target.
- Base mechanism/objective is v41: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported target remains v41 unit fused tangent directions.
- RQ-VAE config frozen: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`, 1000 epochs,
  seed 42, `STRUCTURE_ENABLED=True`, `STRUCTURE_WEIGHT=0.05`, curvature `c=1`, Huber `delta=1`,
  `eps=1e-6`. No config or target-builder parameter changes.

## Mechanism change: full-readout unit-shell angular hyperbolic loss

- RQ-VAE cumulative quantized readout vector `q_i = sum_{l=1}^{3} q_i^{(l)}` (hard quantized levels
  1..3); linear readout `head(x)=W x + b` gives full prediction:
  \[
  p_i = \operatorname{head}(q_i)=Wq_i+b,\qquad t_i=\text{frozen unit target tangent}.
  \]
- Primary readout loss is v41's exact Huber coordinate loss on the full cumulative readout,
  unchanged:
  \[
  \mathcal L_{\mathrm{Huber}}=w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  \operatorname{Huber}_{\delta=1}(p_i-t_i),\qquad w=\text{STRUCTURE\_WEIGHT}=0.05.
  \]
- Full-readout unit-shell angular hyperbolic loss (new):
  \[
  \hat p_i=\frac{p_i}{\max(\|p_i\|_2,\varepsilon)},\qquad
  \hat t_i=\frac{\operatorname{detach}(t_i)}
  {\max(\|\operatorname{detach}(t_i)\|_2,\varepsilon)},\qquad \varepsilon=10^{-6},
  \]
  \[
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i)
  =2\,\operatorname{asinh}\sqrt{
  \sinh^2\!\left(\frac{\|\hat p_i\|-\|\hat t_i\|}{2}\right)
  +\frac12\sinh\|\hat p_i\|\sinh\|\hat t_i\|\,(1-\cos(\hat p_i,\hat t_i))
  +\varepsilon^2},
  \]
  \[
  \mathcal L_{\mathrm{full\text{-}unit\text{-}hyp}}
  =w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i).
  \]
  Equivalently, map the unit normalized predicted/frozen target tangent vectors via origin `exp_0`
  to the c=1 Lorentz hyperboloid and compute the stable elementwise tangent-chart distance; no dense
  B×B matrix is materialized. Because both vectors are normalized, the distance is invariant to
  positive radial scaling of `p` and measures angular branch separation on the unit tangent sphere.
- Total structure loss:
  \[
  \mathcal L_{\mathrm{struct}}
  = w\cdot\operatorname{mean}_{i\in\mathcal V}\operatorname{Huber}_{\delta=1}(p_i-t_i)
  + w\cdot\operatorname{mean}_{i\in\mathcal V}d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i),
  \]
  with shared fixed `w=STRUCTURE_WEIGHT=0.05`; no new tunable weights, temperatures, or parameters.
- Forward/backward/stop-gradient boundary:
  - target `t` is frozen/detached before normalization, so target receives no gradient;
  - gradient of the unit-shell angular loss flows through `F.normalize(p)` to `p=head(q)`, then to
    `head.weight`/`head.bias` and the cumulative quantized readout `q`/encoder path (STE) exactly
    like the primary Huber path; normalization removes the radial component of that auxiliary
    gradient while the primary Huber term still supervises scale and coordinates;
  - no level-1 detach in this variant: the full cumulative readout is supervised directly (in
    contrast to v53/v54 residual-only levels 2+3);
  - invalid target rows masked; `weight=0` or empty mask returns graph-connected zero; zero prediction
    normalization is finite via `eps=1e-6`;
  - reconstruction/quantization losses, Sinkhorn assignment, codebook init, target loader, and
    trainer config are unchanged.
- Conservation/numeric boundaries: `d_H >= 0`; finite for zero/any finite tangent norms;
  `||hat p||, ||hat t|| <= 1`; curvature fixed 1.0; no new trainable parameters; normalization uses
  `F.normalize(..., p=2.0, dim=-1, eps=1e-6)`. On the unit tangent shell hyperbolic ranking is
  order-equivalent to angular cosine ranking (v46/v49), while the stable c=1 Lorentz tangent-chart
  gradient remains a genuine hyperbolic geometric term.

## Verification plan (TDD)

- New failing test before implementation:
  1. full unit-shell loss equals `w * mean d_H(normalize(head(q)), normalize(target))` and differs
     from pure Huber and from unnormalized full Lorentz distance;
  2. residual/target detachment boundary: target `grad is None` after backward; head
     weight/bias grads finite/nonzero; model encoder (and cumulative quantized readout path) receives
     finite nonzero gradients in a combined criterion + structure loss backward;
  3. radial scale invariance of the auxiliary term: with zero bias and `p1=0`, doubling the
     cumulative quantized input doubles `p`, leaving unit-shell angular loss unchanged;
  4. combined structure loss equals `w * Huber(full) + full_unit_shell(w)`; weight=0, empty mask,
     zero prediction are finite/zero; invalid rows masked;
  5. model `forward(..., return_quantized=True)` / `return_levels=True` behavior remains intact
     (default tuple contract unchanged).
- Wiring test asserts `full_unit_shell_hyperbolic_structure_distillation_loss(` is the active
  structure loss call; old residual-only call absent; v55 ARM/target identity.
- One formal Stage2/Stage3 run only; compare v3/v41/v38/v54 via Stage4 diagnostics; no seed rerun,
  no ablation, no parameter tuning.

## Frozen target and TDD verification

- v55 target `results/research/motifgraphsid/motifgraphsid_target_v55_hyperbolic.npz` is a
  byte-identical copy of v41/v50/v51/v53/v54 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- TDD: new full-readout unit-shell test was red before implementation (`AttributeError:
  full_unit_shell_hyperbolic_structure_distillation_loss`), then green; covers exact
  `w*(Huber + unit-shell Lorentz)` formula vs pure Huber/unnormalized Lorentz, radial scale
  invariance, target detachment, cumulative readout/encoder nonzero gradients, combined criterion
  backward, weight=0/empty mask/zero prediction finiteness, and model `return_quantized=True` /
  `return_levels=True` tuple contracts. Full v55 suite: 57 passed.
