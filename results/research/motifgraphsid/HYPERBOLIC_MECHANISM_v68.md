# MotifGraphSID v68 Assignment-Coupled Active-Prototype Hyperbolic Distillation

## Motivation (v66 result + v67 assignment geometry diagnostic)

- v66 added all-row level-1 codebook positive-cosine-squared separation to v54's Huber +
  residual unit-shell loss. It raised L1 active codes to `131` but collapsed assignment
  entropy to `2.969 bits` (`max_bucket=4794`), reduced L2 prefixes to `1622` and L3 triples
  to `8497` (L3 collision `.143620`), and raised quantizer `quant_error` to `.101344`
  warning. Stage3 R@10 fell to `.100880`, `L3|L2` fell to `.3462`, full hits `2499`.
- v67 reproducible audit (`V67_DIAGNOSTIC_ASSIGNMENT_GEOMETRY.json`, sha256
  `418b8cfc4409dcadf2b0bfa0213a123a3a7f484dbabe15fffa68dbd90053948e`) reveals why:
  - v66's all-row separation orthogonalized the table (`table effrank 29.89` vs `8.22`
    for v54), drove used-row pairwise cosine to `0.0001`, and reversed used/unused norm
    ordering (`used/unused norm ratio 0.919` vs `3.963` for v54, `2.814` for v41);
  - v66's largest L1 bucket was already `4763` at epoch 50 and stayed `4794` at epoch
    1000, whereas v41/v54 shrink max bucket from `2099/2602` at epoch 50 to `342/834`;
  - v41/v54 keep larger assigned-row norms, moderate used-row positive cosine
    (`0.295/0.167`), and stronger deep conditional survival (`L3|L2 .7699/.5739`).
- Therefore v68 replaces all-row separation with **assignment-coupled active-prototype
  hyperbolic distillation**: only active level-1 codebook rows are supervised, each through
  the shared hyperbolic readout toward the detached unit target centroid of the items
  assigned to that code, with equal weight per active bucket. Unused rows receive no
  separation gradient; no all-row orthogonalization is imposed.

## Base and frozen target

- Base mechanism/objective remains v54: frozen target v53/v54/v64/v66 bytes; v3-exact
  full-catalog 9913 Euclidean CE + valid-catalog 9885 stop-gradient unit-fused Lorentz
  prototype CE + unit-weight attention-weighted probability-mean Euclidean reverse
  consensus; primary RQ-VAE structure term is v41 Huber on the full cumulative readout
  plus v54 unit-shell residual c=1 Lorentz loss.
- Candidate frozen target `motifgraphsid_target_v68_hyperbolic.npz` must be a byte-identical
  copy of the v41/v54/v64/v66 target: sha256
  `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`, digest
  `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`.
- Frozen RQ-VAE config: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`,
  1000 epochs, seed 42, `STRUCTURE_ENABLED=True`, `STRUCTURE_WEIGHT=0.05`, curvature
  `c=1`, Huber `delta=1`, `eps=1e-6`, Sinkhorn `sk_epsilon=0.003`, `sk_iters=50`;
  no config/target-builder/split/assignment changes.

## Mechanism: v54 readout + assignment-coupled active-bucket hyperbolic prototype distillation

- RQ-VAE forward returns per-level quantized tensors `q_1, q_2, q_3`, cumulative
  `q = q_1 + q_2 + q_3`, hard assignment tokens `c_i` (including level-1 token `c_{1,i}`),
  and shared readout `head(x) = W x + b`.
- v54 terms remain unchanged:
  \[
  p=\operatorname{head}(q),\quad p_1=\operatorname{head}(q_1),\quad
  p_{\mathrm{res}}=W(q_2+q_3),\quad t_{\mathrm{res}}=t-\operatorname{detach}(p_1),
  \]
  \[
  \mathcal L_{\mathrm{Huber}}
  =\frac1{|\mathcal V|}\sum_{i\in\mathcal V}\operatorname{Huber}_{\delta=1}(p_i-t_i),
  \qquad
  d_{\mathrm{res}}=\frac1{|\mathcal V|}\sum_{i\in\mathcal V}
  d_{\mathbb H,c=1}^{\mathrm{unit}}\!\left(
  \operatorname{normalize}(p_{\mathrm{res},i}),
  \operatorname{normalize}(\operatorname{detach}(t_{\mathrm{res},i}))\right).
  \]
- New active-bucket prototype target (detached): over valid rows \(i\in\mathcal V\),
  collect assignment tokens \(c_i=\operatorname{detach}(c_{1,i})\) into active buckets
  \(\mathcal K=\{c_i : i\in\mathcal V\}\); for each active bucket \(k\):
  \[
  \bar t_k=\operatorname{normalize}\!\left(
  \sum_{i\in\mathcal V:\ c_i=k}\operatorname{detach}(t_i)\right),\qquad
  \varepsilon=10^{-6}.
  \]
  Buckets with no valid rows are excluded. Equal weight is given to each active bucket
  (not weighted by bucket frequency); unused codebook rows do not enter the objective.
- New prototype hyperbolic loss: with level-1 codebook embedding table \(E_1\in\mathbb R^{K\times32}\)
  (`raw_module.rq.vq_layers[0].embed.weight`), define prototype prediction without readout
  bias
  \[
  p_k=W E_{1,k},\qquad
  \hat p_k=\operatorname{normalize}(p_k)=\frac{p_k}{\max(\|p_k\|_2,\varepsilon)}.
  \]
  Using the stable c=1 Lorentz tangent-chart unit-shell distance (same formula as v54,
  no dense pair matrix):
  \[
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat a,\hat b)
  =2\operatorname{asinh}\sqrt{
  \sinh^2\!\left(\frac{\|\hat a\|-\|\hat b\|}{2}\right)
  +\frac12\sinh\|\hat a\|\sinh\|\hat b\|\,(1-\cos(\hat a,\hat b))
  +\varepsilon^2},
  \]
  \[
  \mathcal L_{\mathrm{proto}}
  =\frac1{|\mathcal K|}\sum_{k\in\mathcal K}
  d_{\mathbb H,c=1}^{\mathrm{unit}}(\hat p_k,\bar t_k).
  \]
- Total structure loss with single fixed `w=STRUCTURE_WEIGHT=0.05`:
  \[
  \mathcal L_{\mathrm{struct}}
  =w\cdot\operatorname{Huber}(p,t)
  +w\cdot d_{\mathrm{res}}
  +w\cdot\mathcal L_{\mathrm{proto}}
  =w\left(\operatorname{Huber}(p,t)+d_{\mathrm{res}}+\mathcal L_{\mathrm{proto}}\right).
  \]
  No new tunable weights or trainable parameters.
- Forward/backward/stop-gradient boundary:
  - target `t`, level-1 tokens `c_i`, and bucket centroid `\bar t_k` are detached;
  - `L_proto` gradient reaches `E_1` and shared `head.weight` only (no `head.bias`, no
    direct encoder/q2/q3 path); unused codebook rows receive zero prototype gradient;
  - v54 Huber retains full cumulative readout gradient through `head(q)` and all levels
    including `head.bias`; v54 residual loss retains shared `head.weight` and q2/q3/encoder
    residual path with `p1` detached;
  - invalid target rows are excluded from both `\mathcal V` and active bucket means;
    `weight=0`, empty valid mask, or no active tokens return graph-connected zero;
    zero prototype vectors/centroids are finite via `eps=1e-6`; duplicate/empty buckets
    excluded deterministically by sorted active code indices; `K_active>=1`;
  - assignment rules, Sinkhorn L3, KMeans seed, reconstruction/quantization losses,
    trainer config, and target loader remain unchanged.
- Conservation/numeric boundaries: `d_H >= 0`, finite for finite tangent norms;
  `||\hat p_k|| <= 1`, `||\bar t_k|| <= 1`; curvature fixed `c=1`;
  prototype term dimensionless and invariant to positive scaling of `E_1` rows;
  no test/target leakage; no parameter/seed tuning.

## Verification plan (TDD for next round)

1. Red test first for missing `level1_active_prototype_hyperbolic_distillation_loss` and
   `active_prototype_residual_unit_shell_hyperbolic_structure_distillation_loss`, covering:
   - manual active-bucket centroid formula and equal per-active-bucket averaging;
   - exact combined formula `w*(Huber + d_res + L_proto)` matching independent manual
     computation and differing from v54 base (no prototype term);
   - gradient paths: `L_proto` nonzero finite gradients on `E_1` and `head.weight`, zero on
     `head.bias`; unused codebook rows receive zero/direct no prototype gradient; tokens
     detached; target detached; combined loss reaches q1/q2/q3/head weight/bias;
   - scale invariance under positive scaling of codebook rows; weight=0 / empty mask /
     no active tokens / zero vectors finite and zero with graph-connected behavior;
   - wiring: tokens from model forward are passed to the combined loss; only the new
     combined function is called; v68 ARM/target identity; frozen config SHA unchanged.
2. Update two-rank gloo DDP test to run the new combined loss with model-returned tokens,
   verify finite level-1 codebook gradients and cross-rank agreement, plus existing readout
   gradient mean/parameter identity checks.
3. New candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v68_hyperbolic_rq/` copied
   from v54 tree, independent ARM_NAME, v68 target copy; no edits to v3/v41/v54/v64/v66 trees.
4. One formal 4-card 1000-epoch Stage2 then one 4-rank 150-epoch Stage3 only after tests and
   push; write `stage2_metrics/<sid_sha>.json` before Stage3; run Stage4 MCP vs v3 and
   prior best v41/v54 after Stage3.
5. Acceptance comparisons: Stage3 R@10, R@5, NDCG, layer hits + Stage4 validation paired,
   SID layering/migration, target geometry; reject if Stage2 quantizer warning worsens or
   if R@10 fails to exceed v41 `.106168`/v54 `.105482` without preserving deep `L3|L2`/full
   hits. Hypothesis: active-bucket prototype alignment preserves used/unused norm ratio >1
   and moderate used-row cosine, lets max L1 bucket shrink over epochs, keeps L2/L3 distinct
   near v54 (`3536/9263`) with clean quantizer, and improves deep conditional/full hits
   over v66 while competing with v41/v54.
