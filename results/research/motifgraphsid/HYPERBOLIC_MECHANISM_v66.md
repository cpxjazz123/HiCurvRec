# MotifGraphSID v66 Level-1 Codebook Hyperbolic Separation RQ-VAE Distillation

## Motivation (v65 codebook/encoder geometry diagnostic)

- v41 remains the R@5/R@10 reference (`R@5=0.084733`, `R@10=0.106168`, NDCG@10
  `0.077928`, Stage3 `L3|L2=0.7699`, full hits `2630`); v54 is the best hyperbolic
  residual-readout arm (`R@10=0.105482`, clean quantizer `quant_error=0.094341`,
  `effective_rank=7.139`, no warnings).
- v65 reproducible audit (`V65_DIAGNOSTIC_CODEBOOK_ENCODER_GEOMETRY.json`, sha256
  `80b78aef41c3838476e460e4e4cfe6e7e799e18172f95844b3ad8ca471a196d2`) shows that the
  readout-loss variants v54/v60/v64 share a common level-1 collapse: active L1 codes
  fall to `55/49/52` (usage entropy `4.89/4.68/4.82` bits), encoder norm rises to
  `0.466/0.505/0.484`, encoder centered effective rank drops to `7.14/5.80/6.59`,
  and L2 singleton-L3-child fraction falls to `0.514/0.509/0.521`.
- v41 instead keeps `138` active L1 codes (usage entropy `6.63` bits), L2/L3 codebook
  table effective ranks `16.64/19.84`, encoder norm `0.293`, encoder effective rank
  `13.34` (with quantizer warning), and L2 singleton-L3-child fraction `0.737`.
- Therefore v66 tests exactly one new hyperbolic axis after the readout plateau:
  keep v54's exact Huber full-readout + unit-shell residual Lorentz loss, and add a
  bounded **level-1 codebook hyperbolic separation loss** on the unit tangent sphere
  to counter level-1 codebook prototype collapse without adding readout terms.

## Base and frozen target

- Base mechanism/objective is v54/v41: v3-exact full-catalog 9913 Euclidean CE +
  valid-catalog 9885 stop-gradient unit-fused Lorentz prototype CE + unit-weight
  attention-weighted probability-mean Euclidean reverse consensus; primary RQ-VAE
  structure term is v41 Huber on the full cumulative readout plus v54 unit-shell
  residual hyperbolic loss.
- Frozen target `motifgraphsid_target_v66_hyperbolic.npz` is a byte-identical copy
  of the v41/v54/v64 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, content digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`, unit norm 1.0,
  coverage `9885/9922 = 0.9962709`, effective rank 24.60 on the 9,922-row target.
- RQ-VAE config frozen: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`,
  1000 epochs, seed 42, `STRUCTURE_ENABLED=True`, `STRUCTURE_WEIGHT=0.05`, curvature
  `c=1`, Huber `delta=1`, `eps=1e-6`, Sinkhorn `sk_epsilon=0.003`, `sk_iters=50`.
  No config/target-builder/data-split/assignment changes.

## Mechanism: v54 readout + bounded level-1 codebook separation on the unit tangent sphere

- RQ-VAE exposes per-level quantized tensors `q_1, q_2, q_3` and cumulative
  `q = q_1 + q_2 + q_3`; shared linear readout is `head(x) = W x + b`.
- Exact full readout decomposition:
  \[
  p_1=\operatorname{head}(q_1)=Wq_1+b,\qquad
  p_{\mathrm{res}}=W(q_2+q_3),\qquad
  p=\operatorname{head}(q)=p_1+p_{\mathrm{res}}.
  \]
- Primary v41 Huber loss on the full cumulative readout (unchanged):
  \[
  \mathcal L_{\mathrm{Huber}}
  =\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  \operatorname{Huber}_{\delta=1}(p_i-t_i).
  \]
- v54 residual unit-shell c=1 Lorentz tangent-chart loss (unchanged except shared
  fixed weight): with `t_res = t - detach(p1)`, `eps=1e-6`,
  \[
  \hat p_{\mathrm{res},i}
  =\operatorname{normalize}(p_{\mathrm{res},i}),\qquad
  \hat t_{\mathrm{res},i}
  =\operatorname{normalize}(\operatorname{detach}(t_{\mathrm{res},i})),
  \]
  \[
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat a,\hat b)
  =2\operatorname{asinh}\sqrt{
  \sinh^2\!\left(\frac{\|\hat a\|-\|\hat b\|}{2}\right)
  +\frac12\sinh\|\hat a\|\sinh\|\hat b\|\,(1-\cos(\hat a,\hat b))
  +\varepsilon^2},
  \qquad
  d_{\mathrm{res}}=\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_{\mathrm{res},i},\hat t_{\mathrm{res},i}).
  \]
- New level-1 codebook hyperbolic separation term. Let `E1` be the level-1 VQ
  codebook embedding table (`256 x 32`, `raw_module.rq.vq_layers[0].embed.weight`),
  and row unit directions `e_hat_i = E1_i / max(||E1_i||_2, eps)`. On the unit
  tangent sphere at the origin of the c=1 Lorentz hyperboloid, small tangent-chart
  hyperbolic distance corresponds monotonically to high cosine similarity; the
  bounded positive-cosine-squared penalty over distinct codebook rows is
  \[
  \mathcal L_{\mathrm{cb}}
  =\frac{1}{K(K-1)}\sum_{\substack{i,j=1\\i\ne j}}^{K}
  \max\!\left(\cos(\hat e_i,\hat e_j),0\right)^2,\qquad K=256,\ \varepsilon=10^{-6}.
  \]
  `L_cb` is in `[0, 1]`, dimensionless, scale-invariant in `E1`, uses no batch
  assignments or target labels, and does not materialize a batch-by-batch distance
  matrix (only the 256x256 symmetric codebook Gram matrix).
- Total structure loss with the single fixed constant
  `w=STRUCTURE_WEIGHT=0.05` (no new tunable weight; residual term already carries
  `w` inside v54 helper):
  \[
  \mathcal L_{\mathrm{struct}}
  =w\cdot\operatorname{Huber}(p,t)
  +w\cdot d_{\mathrm{res}}
  +w\cdot\mathcal L_{\mathrm{cb}}
  =w\left(\operatorname{Huber}(p,t)+d_{\mathrm{res}}+\mathcal L_{\mathrm{cb}}\right).
  \]
- Forward/backward/stop-gradient boundary:
  - `target` is frozen/detached; `p1` is detached in `t_res`; residual loss gradient
    reaches shared `head.weight` and level-2/level-3 quantized paths, not `q1` or
    `head.bias` directly;
  - primary Huber reaches all levels `q1/q2/q3`, shared `head.weight`, and
    `head.bias`;
  - new codebook term reaches only the level-1 codebook table `E1` parameter,
    which is part of the DDP-wrapped model (`model.parameters()`) and is therefore
    synchronized by DDP automatically; the separate readout `head` keeps the
    trainer's existing manual cross-rank gradient mean; no new trainable parameters;
  - invalid target rows masked; weight `0` or empty mask returns graph-connected
    zero for both `quantized` and `level1_codebook_embeddings`; zero table rows or
    zero residual predictions are finite via `eps=1e-6`; `K<2` returns zero;
  - reconstruction/quantization losses, Sinkhorn assignment, KMeans init (`seed=42`),
    target loader, export and trainer config are unchanged.
- Conservation/numeric boundaries: `0 <= L_cb <= 1`; `d_H >= 0`; all losses finite
  for finite inputs; curvature fixed `c=1`; codebook term dimensionless and
  `E1`-scale-invariant; no target/test leakage; no seed/parameter tuning.

## Verification plan (TDD)

- New failing tests written before implementation (red: missing
  `level1_codebook_hyperbolic_separation_loss` and
  `codebook_separated_residual_unit_shell_hyperbolic_structure_distillation_loss`):
  1. exact formula `w * mean_offdiag(max(cos(normalize(E1)),0)^2)` matches manual
     computation; unit scaling `2.5*E1` leaves loss unchanged; finite nonnegative;
     nonzero finite gradient reaches `E1`; weight=0, `K=1`, and zero-table cases
     are finite/zero with graph-connected gradient;
  2. combined structure loss equals `w*(Huber + d_residual_unit + L_cb)` exactly
     by independent manual formula, differs from v54 base (no `L_cb`), gives
     nonzero finite gradients to `codebook E1`, shared `head.weight`, `head.bias`,
     and all `q1/q2/q3` parts, with no gradient on detached target; weight=0 and
     empty mask return zero;
  3. two-rank gloo DDP test runs the combined loss through `DDP(RQVAE)`, verifies
     finite level-1 codebook gradients and cross-rank agreement, plus existing
     readout gradient cross-rank mean and parameter identity checks;
  4. wiring test asserts the new combined function is the only active structure
     loss call, level-1 codebook embeddings are wired from
     `raw_module.rq.vq_layers[0].embed.weight`, v66 ARM/target identity, and all
     frozen constants/config SHA unchanged.
- Red evidence: targeted new tests failed with `AttributeError` for both new
  functions. Green evidence: full v66 suite **59 passed in 16.06s**
  (`grad + wiring + math + two-rank gloo DDP`).
- One formal Stage2/Stage3 run only; no ablation/no seed rerun/no tuning. Compare
  v66 vs v3 and v41/v54 via Stage4 MCP diagnostics, report validation paired
  top-k delta/McNemar/bootstrap CI, SID layered collision/migration, target
  geometry/neighbor overlap, and Stage3 layer hits.
