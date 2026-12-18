# MotifGraphSID v75 c=1 Lorentz Hyperbolic Quantization Distance with v41 Target/Readout

## Motivation (v73/v74 evidence and untried axis)

- V73 showed v41's best Stage3 R@10 (`0.106168`, full hits `2630`) comes
  from a balanced L1/L2/L3 hierarchy product, not from any single layer or
  target geometry statistic. Perturbing the target (v72, v70) or adding
  residual/prototype readout losses (v54, v68) reshuffles the discrete SID
  partition and loses full hits.
- V74 showed that even an **exact** target isometry (`Q=H_32/sqrt(32)`) —
  preserving norms, pairwise inner products, top-k neighbor sets, c=1
  hyperbolic distances, and Stage4 paired-validation diagnostics exactly —
  still changes the fixed-seed Stage2 optimization path, reshuffles SID
  partitions (L1 `153 vs 138`, L2 `6713 vs 6569`, L3 `9603 vs 9590`), and drops
  Stage3 R@10 to `0.099023`. Non-trainable target-transform branch is closed.
- All 62 prior MotifGraphSID arms (v3 through v74) kept the **identical
  Euclidean `distances/distance.py`**. The registry documents swapping the
  distance metric as a mechanism change ("a candidate that swaps the metric is
  a different experiment, so the choice is made in source"). v41's advantage
  lives in the discrete RQ codebook partition, so the unused mechanism axis is
  the quantization cost metric itself.
- v75 keeps v41's frozen target and exact pure-Huber readout unchanged, and
  changes only the RQ-VAE codebook distance metric from squared Euclidean to
  the stable c=1 Lorentz hyperbolic tangent-chart distance. This is a genuine
  hyperbolic operation entering the assignment cost matrix of the hierarchical
  codebook, directly coupling hyperbolic geometry to the L1/L2/L3 partition
  that Stage3 consumes.

## Base, frozen target, and unchanged framework

- Candidate tree: independent copy of
  `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v41_hyperbolic_rq`, named
  `TIGER_2018_motifgraphsid_v75_hyperbolic_rq`.
- Frozen v41 target remains byte-identical:
  `results/research/motifgraphsid/motifgraphsid_target_v41_hyperbolic.npz`,
  sha256 `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`,
  digest `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`;
  valid `9885/9922`, unit norm, `target_space=hyperbolic_tangent`, curvature
  `1.0`.
- Stage2 structure loss is exactly v41 pure Huber:
  `L_struct = w * Huber_delta1(head(q), target)` with `w=0.05`, `delta=1`.
  No residual hyperbolic loss, prototype/active-prototype loss, target-consensus
  term, separation term, or target transform is added.
- Unchanged from v41: `train_config.json`/`train_config.py`, model encoder,
  RQLayer structure, KMeans seed 42, Sinkhorn epsilon `0.003` and iterations
  `50`, `center_distance`, public L1/L2 argmin and last-level Sinkhorn rule,
  optimizer/scheduler, dataset/splits, 4 cards, `BATCH_SIZE_PER_RANK=4096`,
  global batch `16384`, 1000 epochs, seed 42; Stage3 150 epochs, beam 20,
  deterministic protocol. Only the distance module/registry and the source
  choice `build_distance(CONFIG, name="hyperbolic_lorentz")` change in the
  candidate tree.

## Mechanism: stable c=1 Lorentz tangent-chart hyperbolic distance

For each latent row $x_i\in\mathbb{R}^D$ (residual input at a quantization
level) and codebook vector $c_j\in\mathbb{R}^D$, define tangent radii and angle:

$$
r_i=\|x_i\|_2,\qquad s_j=\|c_j\|_2,\qquad
\cos\theta_{ij}
=\operatorname{clip}\!\left(
\frac{\langle x_i,c_j\rangle}{\max(r_i s_j,\varepsilon)},-1,1
\right),
\qquad \varepsilon=10^{-6}.
$$

Interpret $x_i$ and $c_j$ as origin tangent vectors and map them through the
curvature-$c=1$ Lorentz hyperboloid origin exponential
$\exp_0^{c=1}(x)=(\cosh\|x\|,\sinh\|x\|\,x/\|x\|)$. The geodesic distance on
the c=1 hyperboloid is evaluated by the algebraically equivalent stable
half-angle formula (no 33-dimensional allocation):

$$
d_H^{(c=1)}(x_i,c_j)
=2\,\operatorname{asinh}\!\left(
\sqrt{
\sinh^2\!\left(\frac{r_i-s_j}{2}\right)
+\frac12\sinh r_i\,\sinh s_j\,(1-\cos\theta_{ij})
+\varepsilon^2
}
\right).
$$

- The function is computed in float64 for numerical stability, returns a
  nonnegative `(B, K)` matrix cast back to the input dtype, and is symmetric
  under transposition of left/right vector sets.
- `hyperbolic_distance.py` exports `NAME="hyperbolic_lorentz"`,
  `CURVATURE=1.0`, `EPS=1e-6`, and
  `distances(latent: Tensor, codebook: Tensor) -> Tensor`.
- `distances/__init__.py` registers `"hyperbolic_lorentz"` in `DISTANCES`;
  `train_rqvae.py` selects it in source via
  `DISTANCE = build_distance(CONFIG, name="hyperbolic_lorentz")`.
- No trainable parameters, data-dependent normalization, learned curvature,
  temperature, scale, or trial-selected constant. Curvature c=1 and eps=1e-6
  are fixed from the frozen hyperbolic contract; no tuning.

## Forward / backward and stop-gradient boundaries

- Forward assignment path: each RQ level computes
  `distances(latent, codebook)` from the current residual input and its
  codebook. L1/L2 use the baseline public `argmin(distances)` rule; L3 keeps
  the baseline Sinkhorn assignment (`center_distance` then
  `sinkhorn(epsilon=0.003, iterations=50)` then `argmax`) unchanged. The
  metric only enters the cost matrix; assignment rules are not replaced.
- Quantization forward uses baseline STE:
  `x_q = embedding(selected_code); x_q = x + (x_q - x).detach()`. Commitment
  and codebook losses, reconstruction loss, and pure-Huber structure loss keep
  their baseline formulas and graph paths. No new loss directly differentiates
  `d_H`.
- Target boundary: v41 target is loaded frozen/detached exactly as in v41 and
  receives zero gradient; no target transform.
- Metric boundary: `d_H` has no learned parameters; assignment indices are
  discrete, so no gradient flows through the distance matrix into latent or
  codebook in the training objective. Codebook/latent/encoder/head gradients
  travel through the baseline reconstruction, commitment, quantization, and
  Huber readout paths. During assignment, `d_H` values are finite/nonnegative;
  zero rows are handled by `eps` clamps; Sinkhorn receives the same centered
  normalized bounded geometry as baseline.
- Conservation/boundaries: $d_H\ge 0$; equal vectors give
  $2\operatorname{asinh}(\varepsilon)$ (finite, near zero); zero rows/zero
  codebooks give finite distances; pairwise matrix symmetric when both sides
  share rows; centering preserves finite range; metric callable has no hidden
  state; source contains no absolute paths.

## Verification plan (TDD red -> green, then formal run)

1. **Write failing tests first** in the v75 tree before implementing the
   registry/module:
   - `test_hyperbolic_lorentz_distance_registry_formula_and_boundaries`:
     `build_distance(name="hyperbolic_lorentz")` fails with missing registry
     entry before implementation. After implementation: formula matches manual
     c=1 Lorentz distance reference and symmetry; nonnegative; identical and
     zero vectors finite near `2 asinh(eps)`; gradients finite for moderate
     inputs; fixed constants inspected; deterministic repeated output.
   - `test_hyperbolic_metric_changes_cost_order_vs_euclidean`: on
     deterministic `x=(1,0)`, `c1=(0.2,0)`, `c2=(1/sqrt2,1/sqrt2)`,
     Euclidean squared prefers `c2` while c=1 hyperbolic prefers `c1`;
     confirms metric is not a monotone Euclidean rescaling.
   - `test_quantizer_uses_injected_hyperbolic_metric_and_preserves_assignment_rule`:
     RQLayer injects the same metric object into all 3 VQLayers; L1/L2
     `use_sk=False`; last level has Sinkhorn configured with
     `sk_epsilon=0.003`, `sk_iters=50`; wrapped sinkhorn call count confirms
     last-level Sinkhorn is executed in training mode; forward/backward
     through RQVAE with hyperbolic distance yields finite reconstruction,
     commitment/quantization losses and finite encoder/codebook gradients;
     init labels finite.
   - Wiring test: v75 ARM/mechanism identity, target remains exact v41 SHA/
     digest, config SHA unchanged, pure-Huber `structure_distillation_loss`
     only (no residual/prototype/active-prototype/target-consensus call),
     `build_distance(CONFIG, name="hyperbolic_lorentz")` and registered
     module present, no absolute paths.
   - Existing math/grad/wiring/two-rank gloo DDP tests carry over from v41;
     full candidate suite must pass.
2. Build no new target (v41 frozen target reused); run `commit_guard.py`,
   commit and push v75 candidate tree/spec/TDD logs.
3. One formal Stage2 run via `mcp__stage2_start`; monitor to 1000 epochs; write
   `results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid_sha>.json` per §63 before
   reading Stage3; commit/push.
4. One formal Stage3 run via `mcp__stage3_start`; read final test; write
   `STAGE3_RESULT_v75_hyperbolic.json`; run
   `mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v75_hyperbolic_rq
   --baseline TIGER_2018_motifgraphsid_v41_hyperbolic_rq` and vs
   `TIGER_2018_motifgraphsid_v3_rq`; record validation paired delta/McNemar
   p/bootstrap CI, SID layer collision/migration, target geometry/neighbor
   overlap; commit/push.
5. Acceptance: v75 accepted only if formal Stage3 R@10 exceeds v41's
   `.106168` with clean quantizer diagnostics and improved/balanced hierarchy
   product; if rejected (including collapse/instability from hyperbolic metric
   at c=1), record exact occupancy/layer decomposition and use next round for
   stability analysis/alternate fixed-curvature or codebook initialization
   diagnosis without tuning weights.

## Built candidate and TDD verification (completed)

- Candidate tree: `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v75_hyperbolic_rq/`
  (copied from v41; independent ARM_NAME; no v41/v74 edits).
- Reused frozen v41 target unchanged (sha `4e829b73...`, digest
  `e4479b62...`, coverage `9885/9922`); no new target builder needed.
- Metric module: `distances/hyperbolic_distance.py` with
  `NAME="hyperbolic_lorentz"`, `CURVATURE=1.0`, `EPS=1e-6`; registered in
  `distances/__init__.py`; trainer selects in source
  `build_distance(CONFIG, name="hyperbolic_lorentz")` and keeps pure-Huber
  `structure_distillation_loss` only.
- Config/model/losses/motifgraphsid files byte-identical to v41; absolute-path
  scan clean.
- TDD red evidence (`v75_tdd_red.txt`): 2 targeted failures before
  implementation (missing `hyperbolic_lorentz` registry; v75 ARM not yet
  wired). Targeted green: 9 passed in 9.70s
  (`v75_tdd_green_targeted.txt`). Full v75 suite: **55 passed in 54.25s**
  (`v75_pytest_full.txt`; includes hyperbolic formula/order/quantizer tests,
  v41 math/grad/wiring and two-rank gloo DDP).
