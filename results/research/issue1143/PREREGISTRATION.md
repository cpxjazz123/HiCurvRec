# Issue #1143 pre-registration - v59b exact pair-swap pre-check

Locked before any diagnostic run. This is a training-free offline pre-check;
no Stage2/SID/Stage3/Stage4/R2 and no new training.

## Fixed inputs

- Canonical forward graph `assets/behavior_graph_2018/forward.npz`,
  SHA `775f99b7...`; reciprocal graph `A=B⊙B^T`; 2,052 valid nodes.
- Phase 1 SID `results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json`.
- Phase 1 checkpoint under
  `results/stage2_RQ-VAE/_runs/*/TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth`;
  the checkpoint must reproduce the Phase 1 L1 column exactly.
- Phase 1 target `results/research/issue956/graphrecip_k64_base_coords.npz`
  (unchanged; not used to build the cost model).

## Curvature and cut cost

```text
F_ij   = 4 - d_i - d_j + 3 T_ij
F_orth = F_ij - mean{F : (min d_i,d_j, max d_i,d_j) identical}
Fhat   = F_orth / mean|F_orth|
w_ij   = exp(-|Fhat_ij|)
c_ij   = 1 - w_ij
```

If curvature is constant (including all-zero), `c=0` and the Phase 1 labels are
returned bitwise. The dimensionless `Fhat` is used because raw `F_orth`
underflows `exp(-|F_orth|)`; the edge-degree Spearman is reported, not used as
a gate for this pre-check.

## Independent cost model (M2 correction)

- Valid items are ordered by their first occurrence row in
  `results/stage0_build_parquet_2018/train.parquet` (ties by item id).
- The first half is `fit`, the second half is disjoint `eval`.
- `KMeans(n_clusters=256, n_init=1, max_iter=300, random_state=42)` is fit on
  the **fit encoder latents only**. Phase 1 L1 buckets are never used to build
  centroids.
- The Phase 1 encoder is frozen; this is recorded as a limitation (the encoder
  itself was trained on all items).

## Solver (M1 correction)

- `eta = mean_{fit i} min_k ||z_i-C[k]||² / mean_e c_e`.
- One lexicographic pass over graph edges.
- A swap between two different L1 buckets is accepted only if
  `delta_dist + eta * delta_cut < -1e-12 * scale`.
- Each item moves at most once; no ICM, no capacity, no sweeps.
- Only `eval` items may move; `fit` items stay at the Phase 1 L1 labels.
- Pair swaps preserve every bucket count.

## Null and p-value

- Three fixed seeds `(42, 43, 44)`.
- For each seed, 200 global weight permutations and 200 within-degree-stratum
  permutations (same strata as `F_orth`).
- Each control uses the same `eta`, base labels, eval mask, and solver.
- `p = (1 + #{control cut reduction >= observed}) / (1 + 1200)` pooled;
  per-scheme p-values are also reported.
- `advantage = observed cut reduction - max(control cut reduction)`.
- `degree_jaccard = max Jaccard(moved_observed, moved_degree_control)`.
- `global_jaccard` is reported separately.

## Pass window

All must hold:

1. `reassigned_fraction in [0.03, 0.10]`;
2. `advantage >= 0.02`;
3. pooled `p < 0.05`;
4. `degree_jaccard <= 0.80`.

If all pass -> another issue may authorize a real run. If any fails ->
`PREFIX_CHANNEL_CLOSED` for this Forman/L1 path; no tuning, no re-run, and a
future mechanism must move outside the RQ-VAE prefix path with a new contract.
