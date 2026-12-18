# MotifGraphSID v72 Lorentz Geodesic-Midpoint Target (v38 x v41) with Pure-Huber Readout

## Motivation (v71 target/readout diagnostic)

- v41 remains overall best Stage3 R@10/R@5 (`R@10 .106168`, `R@5 .084733`, `L3|L2 .7699`,
  full hits `2630`); v38 is NDCG best (`NDCG@5 .071521`, `NDCG@10 .078136`, `R@10 .104796`).
- v71 reproducible diagnostic (`V71_DIAGNOSTIC_TARGET_READOUT_GEOMETRY.json`, sha256
  `cf653a879ef57d7f3b36219b69859d292f856fabe87a852cb58aee5d6eca1c97`) shows:
  - v70 target geometry/reference hierarchy is nearly identical to v41 (target top10 overlap
    `.849`, reference overlap@10 `.0185` / enrichment `18.26x` both, hierarchy enrich `1.01`,
    lifts `.95/.986/1.00`), and its readout geometry is nearly identical to v41
    (`cos(full)=.6595 vs .6639`, `cos(p1)=.5716 vs .5766`, Huber `.0085`, prediction norm
    `.6144 vs .6192`, head effrank `16.54 vs 16.51`, encoder effrank `13.47 vs 13.34`);
  - nevertheless v70 Stage3 R@10 fell `.102656 vs .106168` and L1 hits `15210 vs 16048`;
    v70's drop is a sensitive Stage3 effect of subtle target/SID partition shifts, not a
    reference-hierarchy or readout-alignment defect;
  - v38 and v41 targets differ substantially (top10 overlap `.7414`, top50 `.7882`) and
    optimize complementary objectives (v38 uniform reverse-consensus target -> best NDCG;
    v41 attention-weighted reverse-consensus target -> best R@10).
- Explicit readout residual/prototype losses (v54/v60/v64/v66/v68) and trainable target-side
  hyperbolic reverse-consensus consistency (v70) all trail v41 R@10. The next minimal axis
  is a deterministic **hyperbolic midpoint** of the two frozen high-performing targets
  v38 and v41, preserving the pure-Huber v41 readout and adding no trainable/consistency term.

## Base, frozen inputs and leakage boundary

- Frozen input targets (both built only from training prefix/split events; no test labels):
  - v38 target `results/research/motifgraphsid/motifgraphsid_target_v38_hyperbolic.npz`,
    sha256 `65e60300480bfd1f50cc7cae00c14ad6ad3e0559050c1f4b7d4c7fb3ab8f251e`;
  - v41 target `results/research/motifgraphsid/motifgraphsid_target_v41_hyperbolic.npz`,
    sha256 `4e829b73bb928dda15e40e5b2740f9c5bb0464ff100ac8ad4df4b4a117eec574`.
  - Both have identical valid mask (`9885/9922` valid, 9,913 supported catalog) and unit
    tangent coordinates; no test split / validation labels are read by the builder.
- Base readout is exact v41 pure-Huber structure distillation:
  `L_struct = w * Huber_delta=1(head(q), t)`, `w = STRUCTURE_WEIGHT = 0.05`, `delta=1`,
  `eps=1e-6`, shared linear head `p = W q + b`; no residual unit-shell term, no codebook
  prototype/separation term, no target-side consistency loss in Stage2.
- Frozen Stage2 config: 4 cards, `BATCH_SIZE_PER_RANK=4096`, global batch `16384`,
  1000 epochs, seed 42, 3x256 codes of dimension 32, Sinkhorn `sk_epsilon=0.003`,
  `sk_iters=50`, KMeans `random_state=42`; Stage3: 150 epochs, beam 20, deterministic protocol.

## Mechanism: c=1 Lorentz geodesic midpoint of v38 and v41 unit tangent targets

- For each valid item `i`, let `t_i^(38), t_i^(41) in R^32` be the frozen unit tangent
  coordinates from the v38 and v41 targets. Map via the origin exponential to the c=1
  Lorentz hyperboloid (`expmap0`):
  \[
  u_i=\exp_0^{c=1}(t_i^{(38)}),\qquad v_i=\exp_0^{c=1}(t_i^{(41)}),
  \]
  with Minkowski bilinear `<x,y>_L = -x_0 y_0 + \sum_{j=1}^{32} x_j y_j`,
  `<u_i,u_i>_L = <v_i,v_i>_L = -1`.
- Equal-weight Lorentz geodesic midpoint on the hyperboloid:
  \[
  m_i=\frac{u_i+v_i}{\sqrt{-\langle u_i+v_i,u_i+v_i\rangle_L}},\qquad c=1.
  \]
  This point lies on the geodesic bisector of `u_i` and `v_i`; the construction is symmetric
  in v38/v41, has fixed equal 1/2 weights, and introduces no tunable parameter.
- Map back to the origin tangent space and normalize to the unit tangent sphere required by
  the framework's frozen-target contract:
  \[
  t_i^{(72)}
  =\frac{\log_0^{c=1}(m_i)}
  {\max\left(\|\log_0^{c=1}(m_i)\|_2,\ \varepsilon\right)},\qquad \varepsilon=10^{-6}.
  \]
  For invalid rows set `t_i^(72)=0`; valid rows are nonzero unit vectors; `curvature=1.0`,
  `target_space="hyperbolic_tangent"`. The builder saves the new frozen target npz with
  standard v41-compatible header fields and computes its content digest; sha256/digest are
  bound into the new independent v72 candidate tree.
- Forward/backward/stop-gradient boundary:
  - target construction is a deterministic, non-trainable, stop-gradient read-only transform
    of the two frozen targets (`torch.no_grad()` when using torch; no model parameters, no
    gradients, no fusion training); it reads no validation/test labels;
  - Stage2 readout is exact v41 pure Huber: `L = L_RQ + w * Huber(head(q), t^(72))`; no
    residual/prototype/target-consistency loss; exported SIDs and Stage3 protocol unchanged;
  - no new trainable parameters or tunable weights; symmetric equal-weight midpoint cannot
    collapse to either endpoint unless the two tangent directions coincide (then it equals
    that unit direction).
- Numerical boundaries: `m_i` is future timelike unit norm (`<m_i,m_i>_L=-1`) with positive
  time coordinate because both inputs are future timelike; `logmap0` returns finite tangent
  coordinates; unit normalization with `eps=1e-6` avoids zero norm; curvature fixed `c=1`.

## Verification plan (TDD for next round)

1. New failing tests before implementation for a helper
   `lorentz_geodesic_midpoint_tangent(t38, t41, eps=1e-6)` in the v72 candidate tree:
   - exact midpoint value on hyperboloid: normalized Minkowski sum `m` satisfies
     `<m,m>_L=-1`; distance from `m` to each endpoint equal; symmetry `mid(38,41)==mid(41,38)`;
   - identical inputs return same unit direction; distinct inputs produce unit tangent
     target; invalid/zero rows excluded/handled by builder and remain zero in saved target;
   - builder preserves valid mask/coverage 9885/9922, writes digest/sha and stats; target
     loader in candidate tree binds v72 sha/digest and loads unit-norm valid coordinates.
2. Wiring tests assert candidate tree `ARM_NAME=v72`, pure-Huber `structure_distillation_loss`
   only (no residual/prototype/active-prototype readout calls, no new target consistency loss),
   frozen config SHA unchanged, no absolute paths.
3. Build target v72 once deterministically; evaluate v71-style target geometry and independent
   valid reference hierarchy (reference overlap/enrichment/lifts, effective rank, neighbor
   smoothness, target pair overlaps vs v38/v41) and record stats; then one formal 4-card
   1000-epoch Stage2, write `stage2_metrics/<sid_sha>.json` before Stage3, one formal 4-rank
   150-epoch Stage3; run Stage4 MCP vs v3 and v41/v54 after Stage3.
4. Acceptance: Stage3 R@10 must exceed v41 `.106168`, with competitive R@5/NDCG and preserved
   deep `L3|L2`/full hits; if R@10 does not exceed v41/v54 or target hierarchy/quantizer
   degrades, mark rejected and record evidence. No seed rerun, ablation, or parameter tuning.

## Built target and TDD verification (completed)

- Builder: `results/research/motifgraphsid/build_target_v72_hyperbolic.py`; stats:
  `results/research/motifgraphsid/motifgraphsid_target_v72_hyperbolic_stats.json`;
  target: `results/research/motifgraphsid/motifgraphsid_target_v72_hyperbolic.npz`.
- Target sha256 `3941cd1cc906f472b4bfdd2c567a456b3de88587e32ef574538c803483837799`,
  content digest `53c6fb1c57210868fd7e807d6ee9e7958246f5aa0fdbfb896cc88b96e7deaaa6`;
  valid rows 9885/9922; unit norm mean 1.0; mean pairwise cosine `.035657`;
  effective rank `25.172`; input v38-v41 cosine mean `.961226`, midpoint-to-v38/v41
  cosine mean `.990228` both (exact symmetry).
- Candidate tree `stage2_RQ-VAE/TIGER_2018_motifgraphsid_v72_hyperbolic_rq/` copied from
  v41 tree with `ARM_NAME=v72`, exact v41 pure-Huber readout (`structure_distillation_loss`
  only), new target constants bound, and `lorentz_geodesic_midpoint_tangent` helper active.
- TDD red evidence: midpoint helper test failed with `AttributeError` before implementation;
  green evidence: full v72 suite **53 passed in 71.53s** (grad + wiring + math + two-rank
  gloo DDP); config/wiring/no-absolute-path checks passed.
