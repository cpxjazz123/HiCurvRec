# MotifGraphSID v60 Orthogonalized Shared-Head Residual Unit-Shell Hyperbolic RQ-VAE Distillation

## Motivation (v54/v57/v59 results + v56/v58 diagnostics)

- v54 (shared-head residual unit-shell loss) is the best hyperbolic readout variant:
  Stage3 `R@5=0.084127`, `R@10=0.105482`, `NDCG@5=0.070317`, `NDCG@10=0.077184`
  (second-best R@10 overall, beats v3 all four, clean `quant_error=0.094341`,
  `effective_rank=7.139` no warnings, highest L1/L2/L3 hits `22887/5935/3406`), but trails
  v41 (`0.084733/0.106168/0.071007/0.077928`).
- v57 detaching `head.weight` made residual loss almost inert (geometry nearly v41) and Stage3
  `R@10=0.100638`; v59 separate residual head `W_res` preserved shared head effrank
  `16.54`/L1 partition `143`, but `W_res` diverged (`effrank 19.36`, `norm 5.80` vs `W 10.71`,
  `cos(W,W_res)=0.954`) and Stage3 `R@10=0.099588`. Thus isolating residual supervision from
  shared head `W` consistently fails; v54's shared-head gradient coupling is required.
- v54's cost is shared-head drift (`V58_DIAGNOSTIC_HEAD_DETACH_SPECTRUM.json`): head effective
  rank `16.51 -> 21.04`, bias norm `0.151 -> 0.189`, q1 norm `0.253 -> 0.436`, L1 distinct
  `138 -> 55`, target residual projection on p1 `0.136 -> 0.171`.
- v56 diagnostic (`V56_DIAGNOSTIC_ANGULAR_OBJECTIVES.json`) shows orthogonalized residual cosine
  for v54 is `0.4275` (best, vs v41 `0.3794`, v55 `0.3223`) and residual target p1 projection
  fraction `0.1712`; orthogonalizing `p_res`/`t_res` against the level-1 direction therefore
  removes the component aligned with p1 while preserving a residual signal stronger than v41's.
- v60 returns to v54's shared-head residual unit-shell loss and applies this orthogonalization
  against the detached level-1 prediction direction `u1`: residual supervision still adapts shared
  `W` and q2/q3/encoder (restoring v54's active pathway) but cannot push residual predictions along
  the level-1 output direction, targeting lower L1/head interference.

## Base and frozen target

- Frozen target `motifgraphsid_target_v60_hyperbolic.npz` is a byte-identical copy of the
  v41/v50/v51/v53/v54/v57/v59 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`,
  unit norm `1.0`, coverage `0.99627`, effective rank `24.60` on the 9,922-row target.
- Base mechanism/objective is v41: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported target remains v41 unit fused tangent directions.
- RQ-VAE config frozen: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`, 1000 epochs,
  seed 42, `STRUCTURE_ENABLED=True`, `STRUCTURE_WEIGHT=0.05`, curvature `c=1`, Huber `delta=1`,
  `eps=1e-6`. No config/target-builder parameter changes.

## Mechanism change: orthogonalized shared-head residual unit-shell loss

- RQ-VAE exposes per-level hard quantized tensors `q_1, q_2, q_3` and cumulative
  `q = q_1 + q_2 + q_3`; shared linear readout `head(x)=Wx+b`.
- Full prediction decomposition remains exact:
  \[
  p_1=\operatorname{head}(q_1)=Wq_1+b,\qquad
  p_{\mathrm{res}}=Wq_{\mathrm{rest}},\quad q_{\mathrm{rest}}=q_2+q_3,
  \]
  \[
  p=\operatorname{head}(q)=W(q_1+q_{\mathrm{rest}})+b = p_1+Wq_{\mathrm{rest}}.
  \]
- Primary readout loss is v41's exact Huber coordinate loss on the full cumulative readout,
  unchanged:
  \[
  \mathcal L_{\mathrm{Huber}}=w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  \operatorname{Huber}_{\delta=1}(p_i-t_i),\qquad w=\text{STRUCTURE\_WEIGHT}=0.05.
  \]
- Residual target and orthogonal level-1 direction (both detached):
  \[
  t_{\mathrm{res},i}=t_i-\operatorname{detach}(p_{1,i}),\qquad
  u_{1,i}=\frac{\operatorname{detach}(p_{1,i})}
  {\max(\|\operatorname{detach}(p_{1,i})\|_2,\varepsilon)},\quad \varepsilon=10^{-6}.
  \]
- Orthogonalized predicted/target residuals:
  \[
  p_{\mathrm{res},i}^{\perp}
  =p_{\mathrm{res},i}-(p_{\mathrm{res},i}\cdot u_{1,i})\,u_{1,i},
  \qquad
  t_{\mathrm{res},i}^{\perp}
  =t_{\mathrm{res},i}-(t_{\mathrm{res},i}\cdot u_{1,i})\,u_{1,i}.
  \]
- Unit-shell normalization and stable c=1 Lorentz tangent-chart distance:
  \[
  \hat p_i=\frac{p_{\mathrm{res},i}^{\perp}}
  {\sqrt{\|p_{\mathrm{res},i}^{\perp}\|_2^2+\varepsilon^2}},\qquad
  \hat t_i=\frac{\operatorname{detach}(t_{\mathrm{res},i}^{\perp})}
  {\sqrt{\|\operatorname{detach}(t_{\mathrm{res},i}^{\perp})\|_2^2+\varepsilon^2}},
  \]
  \[
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i)
  =2\,\operatorname{asinh}\sqrt{
  \sinh^2\!\left(\frac{\|\hat p_i\|-\|\hat t_i\|}{2}\right)
  +\frac12\sinh\|\hat p_i\|\sinh\|\hat t_i\|\,(1-\cos(\hat p_i,\hat t_i))
  +\varepsilon^2},
  \]
  \[
  \mathcal L_{\mathrm{res\text{-}orth\text{-}hyp}}
  =w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i).
  \]
  Equivalently, orthogonalized unit residuals are mapped via origin `exp_0` to the c=1 Lorentz
  hyperboloid where the stable elementwise tangent-chart distance is evaluated; no dense B×B matrix
  is materialized.
- Total structure loss:
  \[
  \mathcal L_{\mathrm{struct}}
  =w\cdot\operatorname{mean}_{i\in\mathcal V}\operatorname{Huber}_{\delta=1}(p_i-t_i)
  +w\cdot\operatorname{mean}_{i\in\mathcal V}d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i),
  \]
  with shared fixed `w=0.05`; no new tunable weights or parameters.
- Forward/backward/stop-gradient boundary:
  - residual prediction `p_res=Wq_rest` uses shared live `head.weight` (no bias), so its gradient
    flows to shared `W` and `q2/q3` (and via STE the residual quantization/encoder residual path),
    restoring v54's shared-head pathway;
  - `p1`/`u1`/`t_res` in the orthogonalization direction and target are detached; `q1` is not in
    `q_rest`, so residual loss has no direct gradient to `q1` or `head.bias`;
  - primary Huber uses `head(q)` with live `W,b` and all levels; it is the only loss updating
    `W`, `b`, and full readout including level-1 projection (aside from residual loss's shared `W`
    q_rest path);
  - invalid target rows masked; `weight=0` or empty mask returns graph-connected zero; zero
    `p1`/`u1`, zero residuals or near-zero projections are finite via `eps=1e-6` in normalization
    and distance;
  - reconstruction/quantization losses, Sinkhorn assignment, codebook init, target loader, and
    trainer config are unchanged.
- Conservation/numeric boundaries: `d_H >= 0`; finite for zero/any finite tangent norms;
  `||hat p||, ||hat t|| <= 1`; curvature fixed 1.0; no new trainable parameters; normalization uses
  `F.normalize(..., p=2.0, dim=-1, eps=1e-6)`. On the unit tangent shell hyperbolic ranking is
  order-equivalent to angular cosine ranking (v46/v49), while the stable c=1 Lorentz tangent-chart
  gradient remains a genuine hyperbolic geometric term.

## Verification plan (TDD)

- New failing test before implementation (v54 helper does not orthogonalize):
  1. residual-only loss equals `w * mean d_H(normalize(project_perp(W q_rest, u1)), normalize(project_perp(t-detach(head(q1)), u1)))` using detached `u1=normalize(detach(head(q1)))`, and differs from the unorthogonalized unit-shell distance;
  2. residual-only backward reaches shared `head.weight` and q2/q3 with zero/None `q1.grad` and `head.bias.grad`;
  3. aggregate structure loss equals `w * Huber(head(q)) + residual_w`; aggregate backward gives nonzero `head.weight`/bias/q1/q2/q3 gradients;
  4. radial scale invariance when `p1=0` (zero bias); weight=0/empty mask/zero prediction finite/zero;
  5. model `forward(..., return_levels=True)` returns per-level tensors summing to cumulative q.
- Wiring test asserts `residual_unit_shell_hyperbolic_structure_distillation_loss(` active and v60
  ARM/target identity; no old mechanism calls.
- One formal Stage2/Stage3 run only; compare v3/v41/v54/v59 via Stage4 diagnostics; no seed rerun,
  no ablation, no parameter tuning.

## Frozen target and TDD verification

- v60 target `results/research/motifgraphsid/motifgraphsid_target_v60_hyperbolic.npz` is a
  byte-identical copy of v41/v50/v51/v53/v54/v57/v59 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- TDD: new orthogonalized test was red before implementation (v54 unprojected loss
  `0.1253` vs orthogonalized expected `0.1283`), then green; covers exact orthogonal
  projection formula vs unprojected/unnormalized distance, residual-only backward gives
  nonzero shared `head.weight` and q2/q3 grads with zero/None q1 and head.bias grads,
  aggregate loss gives head.weight/bias/q1/q2/q3 grads, radial scale invariance, weight=0/empty
  mask/zero prediction finiteness, and model `return_levels=True` contract. Full v60 suite:
  57 passed.
