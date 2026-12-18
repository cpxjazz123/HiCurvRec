# MotifGraphSID v64 Subspace-Balanced Shared-Head Residual Unit-Shell Hyperbolic RQ-VAE Distillation

## Motivation (v54/v60/v62 results + v63 diagnostic)

- v41 remains R@5/R@10 best (`0.084733/0.106168`, NDCG@10 `0.077928`, L3|L2 `0.7699`,
  full hits `2630`); v54 is best hyperbolic readout (`R@5=0.084127`, `R@10=0.105482`,
  `NDCG@5=0.070317`, `NDCG@10=0.077184`; clean quantizer `quant_error=0.094341`,
  effective rank `7.139` no warnings; highest L1/L2/L3 hits `22887/5935/3406`; reference
  L3 enrichment `26.401`, nested lifts `3.099/1.913`).
- v60 (orthogonalized shared-head residual) keeps a clean quantizer (`quant_error=0.095465`,
  effective rank `5.799`, no warnings), achieves the best residual angular geometry
  (`cos(p_res,t_res)=0.4507`, unit Lorentz `1.1427`) and higher R@5 `0.084450`, but coarsens
  L1/L2 (`49/3205` groups, vs v54 `55/3536` and v41 `138/6569`), lowers L2->L3 nested lift
  `1.278` (v54 `1.913`) and full hits `2572`.
- v62 (level-balanced with live level-1 unit-shell term) is destructive: v63 diagnostic
  (`V63_DIAGNOSTIC_QUANTIZATION_GEOMETRY.json`, sha256
  `881f8d445abe52979b2dbeedec2a8523820d632ea80636c76508a5d83fab795c`) shows
  `quant_error=0.607342` warning, quantizer effective rank `13.945` warning, residual cosine
  `0.2502`, residual prediction norm `0.6187` and target-p1 projection `0.3118`; Stage3 R@10
  `0.100638`. Live level-1/full unit-shell gradients through shared head/q1 must be avoided.
- v63 establishes that v54 (raw residual) and v60 (orthogonalized residual) cleanly bracket the
  useful residual-supervision tradeoff: raw residual favors R@10/full hits/nested L3; orthogonal
  residual favors clean quant/R@5/residual angular alignment. v64 symmetrically averages the two
  residual distances with no level-1 live term and no new tunable weight.

## Base and frozen target

- Frozen target `motifgraphsid_target_v64_hyperbolic.npz` is a byte-identical copy of the
  v41/v50/v51/v53/v54/v57/v59/v60/v62 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`,
  unit norm `1.0`, coverage `0.99627`, effective rank `24.60` on the 9,922-row target.
- Base mechanism/objective is v41: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported target remains v41 unit fused tangent directions.
- RQ-VAE config frozen: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`, 1000 epochs,
  seed 42, `STRUCTURE_ENABLED=True`, `STRUCTURE_WEIGHT=0.05`, curvature `c=1`, Huber `delta=1`,
  `eps=1e-6`. No config/target-builder parameter changes.

## Mechanism change: subspace-balanced shared-head residual unit-shell loss

- RQ-VAE exposes per-level hard quantized tensors `q_1, q_2, q_3` and cumulative
  `q=q_1+q_2+q_3`; shared linear readout `head(x)=Wx+b`.
- Full prediction decomposition remains exact:
  \[
  p_1=\operatorname{head}(q_1)=Wq_1+b,\qquad
  p_{\mathrm{res}}=Wq_{\mathrm{rest}},\quad q_{\mathrm{rest}}=q_2+q_3,
  \qquad p=\operatorname{head}(q).
  \]
- Primary readout loss is v41's exact Huber coordinate loss on the full cumulative readout,
  unchanged:
  \[
  \mathcal L_{\mathrm{Huber}}=w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  \operatorname{Huber}_{\delta=1}(p_i-t_i),\qquad w=\text{STRUCTURE\_WEIGHT}=0.05.
  \]
- Residual target and detached level-1 direction:
  \[
  t_{\mathrm{res},i}=t_i-\operatorname{detach}(p_{1,i}),\qquad
  u_{1,i}=\frac{\operatorname{detach}(p_{1,i})}
  {\max(\|\operatorname{detach}(p_{1,i})\|_2,\varepsilon)},\quad \varepsilon=10^{-6}.
  \]
- Raw and orthogonalized residual views:
  \[
  p_{\mathrm{res},i}^{\perp}=p_{\mathrm{res},i}-(p_{\mathrm{res},i}\cdot u_{1,i})u_{1,i},
  \qquad
  t_{\mathrm{res},i}^{\perp}=t_{\mathrm{res},i}-(t_{\mathrm{res},i}\cdot u_{1,i})u_{1,i}.
  \]
- Unit-shell stable c=1 Lorentz tangent-chart distances for raw and orthogonalized views:
  \[
  d_{\mathrm{raw}}=\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}\!\left(
  \operatorname{normalize}(p_{\mathrm{res},i}),
  \operatorname{normalize}(\operatorname{detach}(t_{\mathrm{res},i}))\right),
  \]
  \[
  d_{\perp}=\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}\!\left(
  \operatorname{normalize}(p_{\mathrm{res},i}^{\perp}),
  \operatorname{normalize}(\operatorname{detach}(t_{\mathrm{res},i}^{\perp}))\right),
  \]
  where
  \[
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat a,\hat b)
  =2\,\operatorname{asinh}\sqrt{
  \sinh^2\!\left(\frac{\|\hat a\|-\|\hat b\|}{2}\right)
  +\frac12\sinh\|\hat a\|\sinh\|\hat b\|\,(1-\cos(\hat a,\hat b))
  +\varepsilon^2}.
  \]
  Equivalently, unit normalized tangent vectors are mapped via origin `exp_0` to the c=1 Lorentz
  hyperboloid where the stable elementwise tangent-chart distance is evaluated; no dense B×B
  matrix is materialized.
- Subspace-balanced auxiliary and total structure loss:
  \[
  \mathcal L_{\mathrm{unit}}^{\mathrm{sub}}
  =\frac{w}{2}\left(d_{\mathrm{raw}}+d_{\perp}\right),
  \qquad
  \mathcal L_{\mathrm{struct}}
  =w\cdot\operatorname{Huber}(p,t)+\mathcal L_{\mathrm{unit}}^{\mathrm{sub}},
  \]
  with fixed `w=0.05`; the `1/2` is the equal average of the raw and orthogonal residual views
  (not a tuned weight). No level-1 live unit term, no new trainable parameters.
- Forward/backward/stop-gradient boundary:
  - both residual distances use shared live `head.weight` on `q_rest=q2+q3` (no bias);
    their gradients reach shared `W` and q2/q3/encoder residual path;
  - `p1/u1/t_res` are detached and `q1` is absent from `q_rest`, so residual terms have no
    direct gradient to `q1` or `head.bias`;
  - primary Huber uses live `head(q)` on shared `W,b` and all levels (v41 exact);
  - target `t` frozen/detached; invalid target rows masked; `weight=0` or empty mask returns
    graph-connected zero; zero/near-zero predictions/projections finite via `eps=1e-6`;
  - reconstruction/quantization losses, Sinkhorn assignment, codebook init, target loader, and
    trainer config unchanged.
- Conservation/numeric boundaries: both distances `>=0`; finite for zero/any finite tangent norms;
  `||hat p||, ||hat t|| <= 1`; curvature fixed 1.0; no new trainable parameters; normalization uses
  `F.normalize(..., p=2.0, dim=-1, eps=1e-6)`. On the unit tangent shell hyperbolic ranking is
  order-equivalent to angular cosine ranking (v46/v49), while the stable c=1 Lorentz tangent-chart
  gradient remains a genuine hyperbolic geometric term.

## Verification plan (TDD)

- New failing test before implementation (v54 helper returns raw distance only):
  1. structure loss equals `w*Huber(head(q),t) + (w/2)*(d_raw + d_perp)` where both distances use
     unit-normalized stable c=1 Lorentz tangent-chart distance, and differs from v54 raw-only
     `w*Huber + w*d_raw`;
  2. residual-only backward gives nonzero shared `head.weight` and q2/q3 grads with zero/None
     `q1.grad` and `head.bias.grad`; aggregate loss gives nonzero head.weight/bias/q1/q2/q3 grads;
  3. radial scale invariance with zero bias, weight=0/empty mask/zero prediction finiteness, and
     model `return_levels=True` output contract intact.
- Wiring test asserts `residual_unit_shell_hyperbolic_structure_distillation_loss(` active and v64
  ARM/target identity; no old mechanism calls.
- One formal Stage2/Stage3 run only; compare v3/v41/v54/v60 via Stage4 diagnostics; no seed rerun,
  no ablation, no parameter tuning.

## Frozen target and TDD verification

- v64 target `results/research/motifgraphsid/motifgraphsid_target_v64_hyperbolic.npz` is a
  byte-identical copy of v41/v50/v51/v53/v54/v57/v59/v60/v62 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- TDD: updated subspace-balanced test was red before implementation (v54 raw-only loss
  `0.1175` vs raw+orth average expected `0.1181`), then green; asserts exact
  `w*Huber + (w/2)*(d_raw+d_perp)` formula, differs from v54 raw-only, shared live W/q2/q3
  gradients with q1/head.bias zero in residual-only backward, aggregate head/bias/q1 gradients,
  scale/zero/empty finiteness, and model `return_levels=True` contract. Targeted 7 passed;
  full v64 suite 57 passed.
