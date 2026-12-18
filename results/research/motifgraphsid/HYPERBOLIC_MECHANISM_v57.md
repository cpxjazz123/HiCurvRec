# MotifGraphSID v57 Head-Detached Residual Unit-Shell Hyperbolic RQ-VAE Readout Distillation

## Motivation (v54 result + v56 angular decomposition diagnostic)

- v54 residual-only unit-shell angular hyperbolic loss is the best hyperbolic readout variant
  (`Stage3 R@5=0.084127`, `R@10=0.105482`, `NDCG@5=0.070317`, `NDCG@10=0.077184`; second-best
  R@10 overall, beats v3 all four, clean `quant_error=0.094341`/`effective_rank=7.139`, no warnings)
  but trails v41 (`0.084733/0.106168/0.071007/0.077928`).
- v55 full-readout unit-shell loss regressed (`R@10=0.102777`, `quant_error=0.414885` warning,
  `effective_rank=16.166` warning) and is rejected.
- v56 diagnostic (`V56_DIAGNOSTIC_ANGULAR_OBJECTIVES.json`, sha256
  `73836bc7c9bef5050ed96dfe5867f7649f1f473443a63c011b86b76464faaa41`) decomposed
  `p_full=head(q)`, `p1=head(q1)`, `p_res=W(q2+q3)` against frozen target and independent
  `valid.parquet` reference:
  - v54 has the **best residual angular geometry** (`cos(p_res,t_res)=0.4436` vs v41 `0.3863`,
    v55 `0.2739`; residual unit Lorentz `1.1490` best; orthogonalized residual cosine `0.4275`
    best) and strongest nested validation-reference lifts (`L1->L2=3.099`, `L2->L3=1.913`,
    L3 enrichment `26.401`);
  - but v54's residual loss also backpropagates into the shared `head.weight`, drifting head
    effective rank `16.51 -> 21.04` and lowering `cos(p1,t)` `0.5766 -> 0.4889`; L1 distinct
    collapses `138 -> 55` and L1/L2 enrichment falls `7.15/16.47 -> 4.45/13.80`;
  - v55 restores L1/L2 separation (`107/6193`) but destroys residual alignment (`0.2739`) and
    breaks `L2->L3` nesting (`lift=0.804`);
  - orthogonalizing `p_res`/`t_res` against `p1` alone lowers v54 cosine (`0.4436 -> 0.4275`)
    and does not stop shared-head drift.
- v57 tests one axis: keep v54's exact residual-levels-2+3 unit-shell hyperbolic loss but **detach
  the shared readout head weight** in the residual predictor, so the residual auxiliary term
  updates only the residual quantization path (`q2/q3` and encoder residual path) while v41's
  primary Huber remains the only gradient to `head.weight`, `head.bias`, and full readout
  (including level-1 projection). Hypothesis: preserve v41's head spectrum and L1 partition
  (`L1 distinct ~138`, clean L1 enrichment) while retaining v54's residual angular alignment and
  nested-refinement benefits.

## Base and frozen target

- Frozen target `motifgraphsid_target_v57_hyperbolic.npz` is a byte-identical copy of the
  v41/v50/v51/v53/v54/v55 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`,
  unit norm `1.0`, coverage `0.99627`, effective rank `24.60` on the 9,922-row target.
- Base mechanism/objective is v41: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported target remains v41 unit fused tangent directions.
- RQ-VAE config frozen: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`, 1000 epochs,
  seed 42, `STRUCTURE_ENABLED=True`, `STRUCTURE_WEIGHT=0.05`, curvature `c=1`, Huber `delta=1`,
  `eps=1e-6`. No config/target-builder parameter changes.

## Mechanism change: head-detached residual unit-shell hyperbolic readout loss

- RQ-VAE exposes per-level hard quantized tensors `q_1, q_2, q_3` and cumulative
  `q = q_1 + q_2 + q_3`. Let `q_rest = q_2 + q_3`; linear readout `head(x)=Wx+b`.
- Full prediction decomposition remains exact:
  \[
  p_1 = \operatorname{head}(q_1) = Wq_1+b,\qquad
  p_{\mathrm{res}} = \operatorname{linear}(q_{\mathrm{rest}}, \operatorname{detach}(W), 0)
  = \operatorname{detach}(W)\,q_{\mathrm{rest}},
  \]
  \[
  p = \operatorname{head}(q) = W(q_1+q_{\mathrm{rest}})+b = p_1 + Wq_{\mathrm{rest}}
  \quad\text{(primary readout keeps undetached }W\text{)}.
  \]
- Primary readout loss is v41's exact Huber coordinate loss on the full cumulative readout,
  unchanged:
  \[
  \mathcal L_{\mathrm{Huber}}=w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  \operatorname{Huber}_{\delta=1}(p_i-t_i),\qquad w=\text{STRUCTURE\_WEIGHT}=0.05.
  \]
- Residual target (only level-1 readout detached; target itself frozen): the frozen target tensor
  requires no grad, so `target` is detached by construction; we still call `.detach()` for explicit
  stop-gradient semantics:
  \[
  t_{\mathrm{res},i}=t_i-\operatorname{detach}(\operatorname{head}(q_{1,i})).
  \]
- Residual unit-shell hyperbolic loss (v54) with detached head weight (v57):
  \[
  \hat p_i=\frac{p_{\mathrm{res},i}}{\max(\|p_{\mathrm{res},i}\|_2,\varepsilon)},
  \qquad
  \hat t_i=\frac{\operatorname{detach}(t_{\mathrm{res},i})}
  {\max(\|\operatorname{detach}(t_{\mathrm{res},i})\|_2,\varepsilon)},\qquad \varepsilon=10^{-6},
  \]
  \[
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i)
  =2\,\operatorname{asinh}\sqrt{
  \sinh^2\!\left(\frac{\|\hat p_i\|-\|\hat t_i\|}{2}\right)
  +\frac12\sinh\|\hat p_i\|\sinh\|\hat t_i\|\,(1-\cos(\hat p_i,\hat t_i))
  +\varepsilon^2},
  \]
  \[
  \mathcal L_{\mathrm{res\text{-}unit\text{-}hyp}}^{\mathrm{head\text{-}detached}}
  =w\cdot\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i).
  \]
  The unit tangent vectors are mapped via origin `exp_0` to the c=1 Lorentz hyperboloid, where this
  stable elementwise tangent-chart distance is computed; no dense B×B pair matrix is materialized.
- Total structure loss:
  \[
  \mathcal L_{\mathrm{struct}}
  = w\cdot\operatorname{mean}_{i\in\mathcal V}\operatorname{Huber}_{\delta=1}(p_i-t_i)
  + w\cdot\operatorname{mean}_{i\in\mathcal V}d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_i,\hat t_i),
  \]
  with shared fixed `w=0.05`; no new tunable weights or parameters.
- Forward/backward/stop-gradient boundary:
  - residual prediction uses `F.linear(q_rest, head.weight.detach(), None)` (no bias): residual loss
    gradient reaches `q_rest = q2+q3` (and via STE the residual quantization/encoder residual path),
    and has **no gradient path to `head.weight`**, `head.bias`, or `q1` (since `p1` in `t_res` is
    detached and q1 is not in q_rest);
  - primary Huber computes `head(q)` with live `head.weight`, `head.bias`, and all levels, so v41's
    coordinate/scale supervision and readout spectrum gradient remain intact;
  - invalid target rows masked; `weight=0` or empty mask returns graph-connected zero; zero residual
    prediction normalization is finite via `eps=1e-6`;
  - reconstruction/quantization losses, Sinkhorn assignment, codebook init, target loader, and
    trainer config are unchanged.
- Conservation/numeric boundaries: `d_H >= 0`; finite for zero/any finite tangent norms;
  `||hat p||, ||hat t|| <= 1`; curvature fixed 1.0; no new trainable parameters; normalization uses
  `F.normalize(..., p=2.0, dim=-1, eps=1e-6)`. On the unit tangent shell hyperbolic ranking is
  order-equivalent to angular cosine ranking (v46/v49), while the stable c=1 Lorentz tangent-chart
  gradient remains a genuine hyperbolic geometric term.

## Verification plan (TDD)

- New failing test before implementation (asserts detached-head behavior that old v54 residual
  helper fails):
  1. exact forward decomposition `p1 + W q_rest == head(q)` holds when using detached W;
  2. residual-only loss equals `w * mean d_H(normalize(W_detached q_rest), normalize(t-detach(head(q1))))`;
  3. residual-only backward reaches q2/q3 and has zero/no gradient on q1 and `head.weight`/bias;
  4. total structure loss equals `w * Huber(head(q)) + residual_w`; after total backward primary
     Huber gives nonzero `head.weight` gradient and q1 gradient;
  5. radial scale invariance on unit shell with `p1=0` and zero bias; weight=0/empty mask/zero
     prediction finite/zero; model `forward(..., return_levels=True)` returns per-level tensors
     summing to cumulative q.
- Wiring test asserts `residual_unit_shell_hyperbolic_structure_distillation_loss(` is active in
  trainer and v57 ARM/target identity; no old mechanism calls.
- One formal Stage2/Stage3 run only; compare v3/v41/v54/v55 via Stage4 diagnostics; no seed rerun,
  no ablation, no parameter tuning.

## Frozen target and TDD verification

- v57 target `results/research/motifgraphsid/motifgraphsid_target_v57_hyperbolic.npz` is a
  byte-identical copy of v41/v50/v51/v53/v54/v55 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- TDD: new head-detached test was red before implementation (residual-only backward gave
  `head.weight.grad` abs-sum `2.919 > 0` under v54's undetached helper), then green; covers exact
  `p1 + W q_rest == head(q)` decomposition, detached-head residual formula, q1/head.weight/bias
  zero gradient in residual-only loss, aggregate Huber gradient gives nonzero head.weight/bias/q1
  gradients, radial scale invariance, weight=0/empty mask/zero prediction finiteness, and model
  `return_levels=True` output. Full v57 suite: 57 passed.
