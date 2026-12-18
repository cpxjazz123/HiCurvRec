# MotifGraphSID v59 Separate Trainable Residual Readout Head Hyperbolic RQ-VAE Distillation

## Motivation (v54/v57 results + v58 head-detach spectrum diagnostic)

- v54 (shared-head residual unit-shell loss) is the best hyperbolic readout variant:
  Stage3 `R@5=0.084127`, `R@10=0.105482`, `NDCG@5=0.070317`, `NDCG@10=0.077184`
  (second-best R@10 overall, beats v3 all four, clean `quant_error=0.094341`,
  `effective_rank=7.139` no warnings, highest L1/L2/L3 hits `22887/5935/3406`) but trails
  v41 (`0.084733/0.106168/0.071007/0.077928`).
- v57 detached `head.weight` in the residual predictor and is rejected
  (`R@10=0.100638`, below v3/v54/v41). v58 diagnostic
  (`V58_DIAGNOSTIC_HEAD_DETACH_SPECTRUM.json`, sha256
  `bd2227becbea58bd3e60f8e679577b8e0b5e1cdbd802941e8f48196a26f2eea1`) shows why:
  - v57 is geometrically almost identical to v41 (`full cos 0.6619 vs 0.6639`,
    `p1 cos 0.5732 vs 0.5766`, `residual cos 0.3878 vs 0.3863`, head effective rank
    `16.525 vs 16.509`, bias `0.1527 vs 0.1513`, residual norm `0.2569 vs 0.2575`), because
    detaching `head.weight` leaves no adaptive residual readout directions; residual loss
    through q2/q3/encoder alone is almost inert;
  - v54's gains/losses come from shared-head drift (`effrank 16.51 -> 21.04`, bias
    `0.151 -> 0.189`, q1 norm `0.253 -> 0.436`, residual cosine `0.386 -> 0.444`,
    L1 distinct `138 -> 55`, reference nested lifts `3.099/1.913`);
  - v57 preserves L1 count `132` but loses Stage3 conditional depth (`L3|L2=0.746` vs v41
    `0.770`, full hits `2493` vs `2630`) and has token migration vs v41 (`L1=0.254`).
- v59 therefore gives the residual hyperbolic readout its own adaptive linear directions
  (`W_res`) while leaving v41's full-readout head `W,b` and Huber objective untouched.

## Base and frozen target

- Frozen target `motifgraphsid_target_v59_hyperbolic.npz` is a byte-identical copy of the
  v41/v50/v51/v53/v54/v57 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`,
  unit norm `1.0`, coverage `0.99627`, effective rank `24.60` on the 9,922-row target.
- Base mechanism/objective is v41: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported target remains v41 unit fused tangent directions.
- RQ-VAE config frozen: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`, 1000 epochs,
  seed 42, `STRUCTURE_ENABLED=True`, `STRUCTURE_WEIGHT=0.05`, curvature `c=1`, Huber `delta=1`,
  `eps=1e-6`. No config/target-builder parameter changes.

## Mechanism change: separate residual readout head `W_res`

- RQ-VAE exposes per-level hard quantized tensors `q_1, q_2, q_3` and cumulative
  `q = q_1 + q_2 + q_3`; shared full readout `head(x)=Wx+b`. Add a second trainable linear
  weight `W_res ∈ R^{32×32}` with **no bias**, initialized deterministically as a copy of the
  initial `W` after rank-0 broadcast (`W_res^{(0)} = W^{(0)}`), so initialization matches v41's
  head directions without introducing tuning constants. `W_res` is an optimizer parameter and is
  saved with the head checkpoint.
- Full prediction decomposition remains exact:
  \[
  p_1 = \operatorname{head}(q_1)=Wq_1+b,\qquad
  p_{\mathrm{res}} = W_{\mathrm{res}}\,q_{\mathrm{rest}},\quad q_{\mathrm{rest}}=q_2+q_3,
  \]
  \[
  p = \operatorname{head}(q)=W(q_1+q_{\mathrm{rest}})+b = p_1 + W q_{\mathrm{rest}}
  \quad\text{(primary readout uses shared }W,b\text{)}.
  \]
- Primary readout loss is v41's exact Huber coordinate loss on the full cumulative readout,
  unchanged:
  \[
  \mathcal L_{\mathrm{Huber}}=w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  \operatorname{Huber}_{\delta=1}(p_i-t_i),\qquad w=\text{STRUCTURE\_WEIGHT}=0.05.
  \]
- Residual target (frozen target; level-1 readout detached):
  \[
  t_{\mathrm{res},i}=t_i-\operatorname{detach}(\operatorname{head}(q_{1,i})).
  \]
- Residual unit-shell hyperbolic loss on the explicit residual head:
  \[
  \hat p_i=\frac{p_{\mathrm{res},i}}{\sqrt{\|p_{\mathrm{res},i}\|_2^2+\varepsilon^2}},
  \qquad
  \hat t_i=\frac{\operatorname{detach}(t_{\mathrm{res},i})}
  {\sqrt{\|\operatorname{detach}(t_{\mathrm{res},i})\|_2^2+\varepsilon^2}},\qquad \varepsilon=10^{-6},
  \]
  \[
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i)
  =2\,\operatorname{asinh}\sqrt{
  \sinh^2\!\left(\frac{\|\hat p_i\|-\|\hat t_i\|}{2}\right)
  +\frac12\sinh\|\hat p_i\|\sinh\|\hat t_i\|\,(1-\cos(\hat p_i,\hat t_i))
  +\varepsilon^2},
  \]
  \[
  \mathcal L_{\mathrm{res\text{-}unit\text{-}hyp}}^{\mathrm{sep\text{-}head}}
  =w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i).
  \]
  Equivalently, unit normalized predicted/target residuals are mapped via origin `exp_0` to the
  c=1 Lorentz hyperboloid where the stable elementwise tangent-chart distance is evaluated; no
  dense B×B matrix is materialized.
- Total structure loss:
  \[
  \mathcal L_{\mathrm{struct}}
  = w\cdot\operatorname{mean}_{i\in\mathcal V}\operatorname{Huber}_{\delta=1}(p_i-t_i)
  + w\cdot\operatorname{mean}_{i\in\mathcal V}d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i),
  \]
  with shared fixed `w=0.05`; no new hyperparameter (no tuning of separate weight, temperature,
  clamp or schedule).
- Forward/backward/stop-gradient boundary:
  - residual prediction `p_res=F.linear(q_rest, W_res, None)` has gradient to `W_res` and to
    `q_rest=q2+q3` (and via STE the residual quantization/encoder residual path);
  - residual loss has **no gradient path to shared `head.weight`/`head.bias` or `q1`**, because
    `t_res` uses detached `head(q1)` and `q1` is absent from `q_rest`;
  - primary Huber uses `head(q)` with live shared `W,b` and all levels; it is the only loss
    updating `W`, `b`, and full-readout including level-1 projection;
  - invalid target rows masked; `weight=0` or empty mask returns graph-connected zero; zero
    residual prediction/target normalization is finite via `eps=1e-6`;
  - in DDP, `W_res` is initialized from rank-0-broadcast shared `W`, its gradients are all-reduced
    like other head params, and it is clipped/optimized together with model+head parameters;
  - reconstruction/quantization losses, Sinkhorn assignment, codebook init, target loader, and
    trainer config are unchanged.
- Conservation/numeric boundaries: `d_H >= 0`; finite for zero/any finite tangent norms;
  `||hat p||, ||hat t|| <= 1`; curvature fixed 1.0; `W_res` adds 1,024 trainable parameters;
  normalization uses `F.normalize(..., p=2.0, dim=-1, eps=1e-6)`. On the unit tangent shell
  hyperbolic ranking is order-equivalent to angular cosine ranking (v46/v49), while the stable
  c=1 Lorentz tangent-chart gradient remains a genuine hyperbolic geometric term.

## Verification plan (TDD)

- New failing test before implementation (old v57 signature has no residual_weight argument):
  1. exact forward decomposition `p1 + W q_rest == head(q)` holds; residual loss uses
     `W_res` for `p_res=F.linear(q_rest, W_res, None)`;
  2. residual-only loss equals `w * mean d_H(normalize(W_res q_rest), normalize(t-detach(head(q1))))`;
  3. residual-only backward gives nonzero `W_res.grad`, nonzero q2/q3 grads, and zero/None
     `head.weight.grad`, `head.bias.grad`, `q1.grad`;
  4. aggregate structure loss backward gives nonzero `head.weight`/`head.bias`/q1/`W_res`/q2/q3
     gradients; total equals `w*Huber(head(q))+residual_w`;
  5. radial scale invariance with `W_res` scaling when `head` output zero; weight=0/empty mask/zero
     prediction finite/zero; model `forward(..., return_levels=True)` output contract intact.
- Wiring test asserts `residual_unit_shell_hyperbolic_structure_distillation_loss(` is active in
  trainer, passes `residual_weight`, and v59 ARM/target identity.
- One formal Stage2/Stage3 run only; compare v3/v41/v54/v57 via Stage4 diagnostics; no seed rerun,
  no ablation, no parameter tuning.

## Frozen target and TDD verification

- v59 target `results/research/motifgraphsid/motifgraphsid_target_v59_hyperbolic.npz` is a
  byte-identical copy of v41/v50/v51/v53/v54/v57 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- TDD: new separate residual head test was red before implementation (`TypeError:
  residual_unit_shell_hyperbolic_structure_distillation_loss() takes 5 positional arguments
  but 6 positional arguments given`), then green; covers exact `p1+W q_rest == head(q)`
  decomposition, `W_res` residual formula, residual-only backward gives nonzero `W_res.grad`
  and q2/q3 grads with zero/None shared `head.weight.grad`/bias/q1 grads, aggregate Huber gives
  nonzero shared head/bias/q1 plus W_res/q2/q3 grads, radial scale invariance, weight=0/empty
  mask/zero prediction finiteness, and model `return_levels=True` contract. Full v59 suite:
  57 passed. Trainer creates `residual_weight = nn.Parameter(head.weight.detach().clone())` after
  rank-0 head broadcast, includes it in optimizer/clip/all-reduce, passes it to training and audit
  residual losses, and saves it in the head checkpoint.
