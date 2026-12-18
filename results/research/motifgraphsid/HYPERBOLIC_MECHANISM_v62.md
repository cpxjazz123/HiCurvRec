# MotifGraphSID v62 Level-Balanced Shared-Head Unit-Shell Hyperbolic RQ-VAE Distillation

## Motivation (v54/v60 results + v61 diagnostic)

- v41 remains R@5/R@10 best (`0.084733/0.106168`, NDCG@10 `0.077928`); v54 is the best
  hyperbolic readout variant (`R@5=0.084127`, `R@10=0.105482`, `NDCG@5=0.070317`,
  `NDCG@10=0.077184`; clean `quant_error=0.094341`, `effective_rank=7.139` no warnings;
  highest L1/L2/L3 hits `22887/5935/3406`), while v60 orthogonalized shared-head residual
  supervision achieved `R@5=0.084450` (above v54/v38/v3) but coarsened L1 to `49` groups/max `991`
  and lowered R@10/NDCG (`0.103827/0.076420`).
- v61 diagnostic (`V61_DIAGNOSTIC_ORTHOGONALIZED_GEOMETRY.json`, sha256
  `b41948d5143a81bfa175af4a846ef9b61f4d9429eb1f577020ffac4d073dcfdf`) shows:
  - v54/v60 residual losses improve residual angular geometry (`cos(p_res,t_res) 0.3863 ->
    0.4436 -> 0.4507`, residual unit Lorentz `1.2093 -> 1.1490 -> 1.1427`, neighbor consistency
    `0.2642 -> 0.3800 -> 0.3884`);
  - but at the same time `cos(p1,t)` falls `0.5766 -> 0.4889 -> 0.4828`, q1 norm rises
    `0.2525 -> 0.4356 -> 0.4769`, target residual projection onto p1 rises `0.1357 -> 0.1712 ->
    0.1852`, and head effective rank drifts `16.509 -> 21.041 -> 20.530`;
  - L1 distinct collapses `138 -> 55 -> 49`, reference L1/L2 enrichment falls
    `7.149/16.466 -> 4.453/13.802 -> 4.126/12.665`, and L2->L3 nested lift drops for v60
    (`1.9128 -> 1.2785`); Stage3 L3|L2 falls from v41 `0.7699` to v54 `0.5739`/v60 `0.5622`,
    and full hits `2630 -> 2613 -> 2572`.
- v62 therefore balances the shared-head unit-shell auxiliary loss across both level groups:
  anchor the level-1 readout `p1=head(q1)` against the frozen unit target `t` (to preserve L1
  semantic granularity/head spectrum) while retaining v54's residual-levels-2+3 angular term
  `W(q2+q3)` vs `t-detach(p1)`. Same total auxiliary weight fixed at `w=0.05`, split as equal
  0.5/0.5 average over the two level groups; no new tunable constant, no separate residual head.

## Base and frozen target

- Frozen target `motifgraphsid_target_v62_hyperbolic.npz` is a byte-identical copy of the
  v41/v50/v51/v53/v54/v57/v59/v60 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`,
  unit norm `1.0`, coverage `0.99627`, effective rank `24.60` on the 9,922-row target.
- Base mechanism/objective is v41: v3-exact full-catalog 9913 Euclidean CE + valid-catalog 9885
  stop-gradient unit-fused Lorentz prototype CE + unit-weight attention-weighted probability-mean
  Euclidean reverse consensus; exported target remains v41 unit fused tangent directions.
- RQ-VAE config frozen: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`, 1000 epochs,
  seed 42, `STRUCTURE_ENABLED=True`, `STRUCTURE_WEIGHT=0.05`, curvature `c=1`, Huber `delta=1`,
  `eps=1e-6`. No config/target-builder parameter changes.

## Mechanism change: level-balanced shared-head unit-shell hyperbolic loss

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
- Level-1 unit-shell hyperbolic term (new):
  \[
  \hat p_{1,i}=\frac{p_{1,i}}{\sqrt{\|p_{1,i}\|_2^2+\varepsilon^2}},\qquad
  \hat t_i=\frac{\operatorname{detach}(t_i)}
  {\sqrt{\|\operatorname{detach}(t_i)\|_2^2+\varepsilon^2}},\qquad \varepsilon=10^{-6},
  \]
  \[
  d_{1}=\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_{1,i},\hat t_i),
  \]
  where \(d_{\mathbb H,c=1}^{\mathrm{unit}}\) is the stable elementwise tangent-chart Lorentz
  distance defined below.
- Residual-levels-2+3 unit-shell hyperbolic term (v54, unchanged):
  \[
  t_{\mathrm{res},i}=t_i-\operatorname{detach}(p_{1,i}),\qquad
  \hat p_{\mathrm{res},i}=\frac{p_{\mathrm{res},i}}
  {\sqrt{\|p_{\mathrm{res},i}\|_2^2+\varepsilon^2}},\qquad
  \hat t_{\mathrm{res},i}=\frac{\operatorname{detach}(t_{\mathrm{res},i})}
  {\sqrt{\|\operatorname{detach}(t_{\mathrm{res},i})\|_2^2+\varepsilon^2}},
  \]
  \[
  d_{\mathrm{res}}=\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_{\mathrm{res},i},\hat t_{\mathrm{res},i}).
  \]
  Stable c=1 Lorentz tangent-chart distance for unit vectors \(\hat a,\hat b\):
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
- Level-balanced auxiliary loss and total structure loss:
  \[
  \mathcal L_{\mathrm{unit}}^{\mathrm{balanced}}
  =\frac{w}{2}\left(d_1+d_{\mathrm{res}}\right),
  \]
  \[
  \mathcal L_{\mathrm{struct}}
  =w\cdot\operatorname{mean}_{i\in\mathcal V}\operatorname{Huber}_{\delta=1}(p_i-t_i)
  +\mathcal L_{\mathrm{unit}}^{\mathrm{balanced}},
  \]
  with fixed `w=0.05`; the `1/2` is the equal average over the two level groups (level-1 and
  residual levels 2+3), not a tuned constant. No new tunable parameters.
- Forward/backward/stop-gradient boundary:
  - level-1 term uses live `p1=head(q1)` and frozen target `t`; gradients flow to shared
    `head.weight`, `head.bias`, and `q1` (through STE/encoder level-1 path), anchoring L1
    direction/granularity;
  - residual term uses shared live `head.weight` on `q_rest=q2+q3` (no bias), target residual
    `t_res=t-detach(head(q1))` with `p1` detached and `q1` absent from `q_rest`, so it updates
    shared `W` and q2/q3/encoder residual path with no direct gradient to `q1` or `head.bias`
    from this term;
  - target `t` is frozen/detached in both terms; primary Huber remains v41 exact on full `head(q)`;
  - invalid target rows masked; `weight=0` or empty mask returns graph-connected zero; zero
    predictions/targets are finite via `eps=1e-6` normalization/distance;
  - reconstruction/quantization losses, Sinkhorn assignment, codebook init, target loader, and
    trainer config are unchanged.
- Conservation/numeric boundaries: `d_H >= 0`; finite for zero/any finite tangent norms;
  `||hat p||, ||hat t|| <= 1`; curvature fixed 1.0; no new trainable parameters; normalization uses
  `F.normalize(..., p=2.0, dim=-1, eps=1e-6)`. On the unit tangent shell hyperbolic ranking is
  order-equivalent to angular cosine ranking (v46/v49), while the stable c=1 Lorentz tangent-chart
  gradient remains a genuine hyperbolic geometric term.

## Verification plan (TDD)

- New failing test before implementation (v54 helper lacks level-1 term):
  1. level-balanced structure loss equals `w*Huber(head(q),t) + (w/2)*(d_res + d_1)` where both
     distances use unit-normalized stable c=1 Lorentz tangent-chart distance, and differs from
     v54 un-balanced `w*Huber + w*d_res`;
  2. new `level1_unit_shell_hyperbolic_readout_loss` equals `w*d_1` and its backward gives nonzero
     `head.weight`/`head.bias`/q1 gradients with finite values;
  3. residual-only loss backward gives nonzero shared `head.weight` and q2/q3 gradients, zero/None
     `q1.grad` and `head.bias.grad`;
  4. aggregate structure loss backward gives nonzero head.weight/bias/q1/q2/q3 gradients; radial
     scale invariance, weight=0/empty mask/zero prediction finiteness, and model
     `return_levels=True` output contract intact.
- Wiring test asserts `residual_unit_shell_hyperbolic_structure_distillation_loss(` active and v62
  ARM/target identity; no old mechanism calls.
- One formal Stage2/Stage3 run only; compare v3/v41/v54/v60 via Stage4 diagnostics; no seed rerun,
  no ablation, no parameter tuning.

## Frozen target and TDD verification

- v62 target `results/research/motifgraphsid/motifgraphsid_target_v62_hyperbolic.npz` is a
  byte-identical copy of v41/v50/v51/v53/v54/v57/v59/v60 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- TDD: new level1 helper test was red before implementation (`AttributeError:
  level1_unit_shell_hyperbolic_readout_loss`), then green; existing residual test updated to
  exact level-balanced formula `w*Huber + 0.025*(d_res+d_1)` (old un-balanced value differs),
  level1 backward gives nonzero q1/head.weight/head.bias grads, residual-only keeps shared
  head.weight/q2/q3 grads with q1/bias zero, aggregate gradients/scale/zero/empty/model-levels
  contract covered. Targeted 8 passed; full v62 suite 58 passed.
