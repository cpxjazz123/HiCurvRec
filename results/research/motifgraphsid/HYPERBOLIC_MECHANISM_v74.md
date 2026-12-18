# MotifGraphSID v74 Hadamard Tangent-Isometry Target with Pure-Huber Readout

## Motivation (v73 diagnostic evidence)

V73 (`V73_DIAGNOSTIC_SID_SENSITIVITY.json`,
`V73_DIAGNOSTIC_REPORT.md`) shows:

- v41 is best because its full-hit/R@10 hierarchy product is balanced
  (`L1_rate * P(L2|L1) * P(L3|L2) * P(full|L3)` = `2630/24772`), not because
  any single layer or target-geometry statistic is maximal.
- v72's target is nearly v41's (itemwise cosine `.990228`, top-10 neighbor
  overlap `.8552`, v41 top-1 neighbor mean rank `1.37`) yet its learned L2/L3
  SID partitions are largely reshuffled (`ARI .161/.304`) and Stage3 R@10 drops
  `.517pp`.
- v54 and v68 use **byte-identical v41 target files** (same sha256) and still
  obtain different SID partitions (`L1 ARI .237/.193`, `L2 ARI .139/.102`) and
  different Stage3 results (`.105482` vs `.101041`) because their extra readout
  losses alter optimization.
- Therefore no *approximate* target/readout perturbation is a reliable way to
  preserve v41 SID semantics, and residual/prototype/target-consensus terms are
  already ruled out by the v54/v60/v64/v66/v68 failures.

The minimal falsifiable remaining question is whether an **exact target
isometry** preserves v41's SID semantics and Stage3 behavior. v74 tests that
with a deterministic, non-trainable orthogonal transform of the frozen v41
target that leaves all pairwise inner products, norms, nearest-neighbor sets,
and c=1 hyperbolic distances unchanged, while keeping v41's exact pure-Huber
readout and adding no residual/prototype/target-consensus term.

## Base and frozen input

- Base candidate tree: exact copy of
  `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v41_hyperbolic_rq`; only
  `ARM_NAME`, target constants/builder wiring, and v74-specific tests change.
  `train_config.py`, `config/train_config.json`, model/layers/quantizer,
  Sinkhorn assignment, optimizer/scheduler, data split and target loader
  behavior other than the new frozen target bytes remain identical to v41.
- Frozen input target: v41 target
  `results/research/motifgraphsid/motifgraphsid_target_v41_hyperbolic.npz`,
  sha256 `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`,
  digest `e4479b62f527234f6ea7000043aa6cdb1e354ba60c4c03374d929884ea2538e4`,
  coverage `9885/9922` target-valid items, unit-norm rows (`norm ≈ 1.0`,
  `max |norm-1| < 1.3e-7`), mean pairwise cosine `.03670`, effective rank
  `24.600`.
- v41 target was built only from training-prefix/split events as frozen in its
  target stats/result; v74 reads only that frozen `.npz`. No validation/test
  labels, test.parquet, or training fusion events are read or used to choose the
  transform.
- No parameter, weight, seed, epoch, split, threshold, or transform-orientation
  tuning. The transform is fixed analytically below before seeing any Stage3
  score.

## Mechanism: fixed Hadamard orthogonal tangent isometry

Let `d = 32` be the frozen tangent/target dimension. Define the deterministic
normalized Hadamard matrix

$$
H_2=\begin{pmatrix}1&1\\1&-1\end{pmatrix},\qquad
H_{32}=H_2^{\otimes 5},\qquad
Q=\frac{1}{\sqrt{32}}H_{32}\in\mathbb{R}^{32\times 32}.
$$

$Q$ is fixed, data-independent, and orthogonal:

$$
Q^\top Q = QQ^\top = I_{32},\qquad Q_{jk}\in\{+1/\sqrt{32},-1/\sqrt{32}\}.
$$

For every item row $i$ with valid mask $v_i\in\{0,1\}$ and frozen v41 tangent
target $t_i^{(41)}\in\mathbb{R}^{32}$:

$$
t_i^{(74)}=
\begin{cases}
Q\,t_i^{(41)}, & v_i=1,\\
0, & v_i=0.
\end{cases}
$$

Properties (exact up to float32/float64 roundoff):

1. Norms preserved: $\|Q t_i\|_2=\|t_i\|_2$ (unit tangent shell remains unit).
2. Pairwise inner products preserved:
   $\langle Q t_i, Q t_j\rangle=\langle t_i,t_j\rangle$; therefore all
   item-item cosines, mean pairwise cosine, effective rank of the target
   covariance (up to numerical roundoff), and the exact top-k neighbor sets are
   preserved.
3. Hyperbolic isometry: this $Q$ is a linear orthogonal rotation fixing the
   origin of the tangent space; under the c=1 hyperboloid exponential map
   $u_i=\exp_0^{c=1}(t_i)$, the pairwise c=1 Lorentz distance depends only on
   $\|t_i\|$, $\|t_j\|$, and $\langle t_i,t_j\rangle$:
   $$
   d_H^{(c=1)}(t_i,t_j)
   =2\,\operatorname{asinh}\!\left(
   \sqrt{\sinh^2\!\left(\frac{\|t_i\|-\|t_j\|}{2}\right)
   +\frac12\sinh\|t_i\|\sinh\|t_j\|\,(1-\cos\theta_{ij})+\varepsilon^2}
   \right),
   $$
   which is identical for $t^{(74)}$ and $t^{(41)}$. Thus the transform is an
   origin-fixing isometry of the c=1 Lorentz hyperboloid as well as of the
   tangent chart.
4. Determinism: $Q$ has no fitted/data-dependent parameters and no sign choices
   based on validation/test performance; applying the same row order and
   float32/float64 cast yields one target file.

Only the coordinate orientation of the target is rotated; all intrinsic target
geometry and hierarchy are preserved by construction. This directly tests
whether v41's SID/Stage3 semantics are invariant to target orientation/isometry.

## Forward / backward and stop-gradient boundaries

- Target builder (`build_target_v74_hyperbolic.py`): read-only deterministic
  transform of the frozen v41 target array under `torch.no_grad()` or NumPy; no
  model parameters, no trainable weights, no data-dependent statistics fitted on
  validation/test; writes a new frozen `.npz` and stats/digest. Invalid rows
  remain exactly zero; no renormalization is needed (or if applied, clamps only
  float roundoff) and must preserve zero/nonzero mask.
- Stage2 trainer: target $t^{(74)}$ is loaded as a frozen tensor with
  `requires_grad=False`/detached; no gradient flows back into the target
  transform. The Stage2 readout loss is exactly v41's pure Huber coordinate
  distillation:
  $$
  \mathcal L_{\mathrm{struct}}(q,t^{(74)})
  =w\,\frac{1}{|\mathcal V|}\sum_{i\in\mathcal V}
  \operatorname{Huber}_{\delta=1}\bigl(\operatorname{head}(q)_i-t_i^{(74)}\bigr),
  \qquad w=\text{STRUCTURE\_WEIGHT}=0.05,
  $$
  where `head` is the same shared linear readout (`W q + b`) and `q` is the
  cumulative RQ-VAE quantized representation. No residual hyperbolic loss, no
  prototype/active-prototype term, no target-consensus/geometry-consistency term,
  no separation term.
- Gradients: Huber loss gradients flow through `head(q)` to `W`, `b`, and the
  quantized/encoder path exactly as in v41; target $t^{(74)}$ and transform $Q$
  receive zero gradient. Reconstruction/quantization/commitment/codebook losses,
  Sinkhorn L3 assignment, codebook init (`seed=42`, deterministic KMeans), and
  all model/trainer state remain v41-exact.
- Conservation/boundaries: Huber is nonnegative, finite, zero iff prediction
  equals target; invalid rows masked, empty mask returns graph-connected zero
  with finite gradients; unit target norms stay finite; no NaNs from `H_32`
  construction; target transform does not touch SID export or Stage3 code.

## Fixed constants (no tuning)

- `ARM_NAME = "TIGER_2018_motifgraphsid_v74_hyperbolic_rq"`; independent tree,
  never edits v3/v41/v54/v68/v70/v72 trees, results, or runs.
- Stage2 protocol: 4 cards, `BATCH_SIZE_PER_RANK=4096` (global 16384), 1000
  epochs, seed 42, deterministic MCP environment (`GENREC_DETERMINISTIC=1`,
  strict/TF32-off), `STRUCTURE_ENABLED=True`, `STRUCTURE_WEIGHT=0.05`,
  `Huber delta=1`, `eps=1e-6`, c=1 convention matching v41/v72 specs.
- Stage3 protocol: 150 epochs, beam 20, seed 42, deterministic protocol
  unchanged; no early stop, no test tuning; one formal Stage2 run and one
  formal Stage3 run (no seed/ablation repeats per CLAUDE §19g).
- Transform constants: `d=32`, `H_2` as above, `H_32=H_2^{⊗5}`,
  `Q=H_32/sqrt(32)`, no learned parameters, no validation-selected orientation.

## TDD plan (red tests first, then implementation)

1. **Helper formula test (red before implementation)**:
   `test_hadamard_isometry_tangent_transform_preserves_norms_inner_products_and_hyperbolic_distance`
   fails with missing `hadamard_isometry_tangent`:
   - `Q^T Q == I`, `Q Q^T == I`, entries ±`1/sqrt(32)`, deterministic repeated
     call bitwise identical;
   - norm preservation and pairwise inner-product preservation on random unit
     vectors including orthogonal/identical/antipodal pairs;
   - c=1 hyperbolic distance `hyperbolic_distance_tangent_matrix` equal for
     original and transformed pairs within `1e-6` (including both zero rows and
     invalid rows);
   - zero/invalid rows stay zero; no gradient into target transform.
2. **Target builder test**:
   `test_build_v74_target_isometry_stats_and_digest` builds target from frozen
   v41 input once; checks output sha256/digest, valid count `9885/9922`,
   coverage `.99627`, norm mean/range, mean pairwise cosine `.03670` and
   effective rank `24.600` equal to v41, top-10 neighbor overlap exactly `1.0`
   vs v41, and records itemwise cosine to v41 (orientation differs from identity)
   in stats. No test/validation labels read.
3. **Trainer wiring test**:
   candidate tree `ARM_NAME == TIGER_2018_motifgraphsid_v74_hyperbolic_rq`,
   v74 target path/sha bound in constants, config SHA equal to v41 config,
   only pure-Huber `structure_distillation_loss` is called/imported; no
   residual/prototype/active-prototype/target-consensus calls; target tensor
   detached; target loader uses four-level SID contract unchanged.
4. **Math / gradient / DDP tests** (v74 candidate tree):
   Huber loss exact vs manual formula on train-like batch; finite gradients
   reach readout head/encoder/q and target/Q receive none; loss decreases on
   real-model batch; two-rank gloo DDP produces identical parameter gradients
   and finite codebook/head gradients; deterministic repeated forward matches
   with fixed seed.

## Formal run, diagnostics, and acceptance

1. Copy v41 tree -> new v74 tree; bind target constants/ARM; run targeted TDD
   red->green then full candidate tests (`pytest`); run
   `python3 tools/commit_guard.py`, commit and push candidate/target/spec.
2. Run `mcp__stage2_start` for the v74 tree once; monitor to 1000 epochs; after
   SID export persist `results/stage2_RQ-VAE/<ARM>/stage2_metrics/<sid_sha>.json`
   with §63 metrics (L1 hard ER, positive/negative prefix hits, distinct
   prefixes, L2/L3 collision, quantization/effective rank) before reading
   Stage3 scores; commit/push.
3. Run `mcp__stage3_start` once; read final test; write
   `STAGE3_RESULT_v74_hyperbolic.json`; run
   `mcp__stage4_collect --arm TIGER_2018_motifgraphsid_v74_hyperbolic_rq --baseline TIGER_2018_motifgraphsid_v41_hyperbolic_rq`
   and vs `TIGER_2018_motifgraphsid_v3_rq`; record validation paired
   delta/McNemar p/bootstrap CI, SID layer collision/migration, target
   geometry/neighbor overlap; commit/push.
4. Decision: v74 is accepted only if formal Stage3 R@10 exceeds v41's
   `.106168` with clean quantizer diagnostics and hierarchy balance; if it
   does not beat v41, reject it. Regardless of win/lose, if v74's exact
   isometric target still reshuffles SID partitions and lowers full hits,
   conclude that v41 SID semantics are optimization-path/orientation-sensitive
   and close the non-trainable target-transform branch; do not repeat further
   target rotations/interpolations. If it preserves/near-preserves v41
   semantics, record orientation-invariance evidence and use it only to inform
   a later explicit hierarchy-balance mechanism, not to retune seeds.

## Built target and TDD verification (completed)

- Builder: `results/research/motifgraphsid/build_target_v74_hyperbolic.py`;
  stats: `results/research/motifgraphsid/motifgraphsid_target_v74_hyperbolic_stats.json`;
  target: `results/research/motifgraphsid/motifgraphsid_target_v74_hyperbolic.npz`.
- Target sha256 `7a1f3c3b74c88a4b50b9908d095fb31dc3ff007970e150bda0adaf9d9e3a5f89`,
  content digest `1acb48a79bb69b122ed121cde47b841620cf177a640ae4ec30483f6c7cd56dc0`;
  valid rows `9885/9922`; coverage `.9962709`; target space
  `hyperbolic_tangent`; curvature `1.0`; norm mean `1.0`, range
  `[0.99999988, 1.00000012]`; mean pairwise cosine `.036702`; effective rank
  `24.600`; top-1 variance fraction `.074734`.
- Transform verification: orthogonality max abs error `1.11e-16`, entry
  magnitude `1/sqrt(32)=0.1767767`, deterministic no-grad; itemwise cosine to
  v41 mean `.006065` (not identity orientation); top-10 neighbor overlap with
  v41 = `1.0`; sample c=1 hyperbolic pairwise distance max abs error
  `1.96e-8` over the first 128 valid rows.
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v74_hyperbolic_rq/`
  copied from v41 with `ARM_NAME=v74`, pure-Huber `structure_distillation_loss`
  readout only, `hadamard_isometry_tangent` helper active, new target constants
  bound; config/model/layers/Sinkhorn path byte-identical to v41; source
  absolute-path scan clean.
- TDD red evidence (`v74_tdd_red.txt`): 2 targeted failures before
  implementation (`AttributeError: hadamard_isometry_tangent`; v74 ARM not yet
  wired). Targeted green: 3 passed in 5.15s
  (`v74_tdd_green_targeted.txt`). Full v74 suite: **53 passed in 65.06s**
  (`v74_pytest_full.txt`; math + grad + wiring + two-rank gloo DDP).
