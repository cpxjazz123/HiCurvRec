# Issue #1144 pre-registration - v59c aligned signed pair-swap

Locked before the diagnostic run. Training-free offline pre-check; no
Stage2/SID/Stage3/Stage4/R2 and no new training.

## Fixed inputs

- Canonical forward graph `assets/behavior_graph_2018/forward.npz`,
  SHA `775f99b7...`; reciprocal graph `A=B⊙B^T`; 2,052 valid nodes.
- Phase 1 SID `results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json`.
- Phase 1 checkpoint
  `results/stage2_RQ-VAE/_runs/stage2_5d6f645f1df544c6b4034c1e818481a0/TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth`,
  SHA `47f0ab77...`; its L1 column equals the Phase 1 SID.
- Train frame `results/stage0_build_parquet_2018/train.parquet`.

## D3: signed orthogonal cut cost

```text
F_ij   = 4 - d_i - d_j + 3 T_ij
F_orth = F_ij - mean{F : (min d_i,d_j, max d_i,d_j) identical}
Fhat   = F_orth / mean|F_orth|
z      = (Fhat - mean(Fhat)) / std(Fhat)
c_ij   = exp(clip(z, -3, 3))
```

Positive curvature has a high cut cost; negative curvature has a low cut cost.
Constant curvature (including all-zero) gives `c=0` and returns Phase 1
bitwise. `assert_degree_orthogonal` requires `|rho(c, d_i+d_j)| <= 0.3`.

## D1: independent centers + Hungarian alignment

- Valid items are ordered by first occurrence row, ties by item id; first half
  `fit`, second half disjoint `eval`.
- `KMeans(n_clusters=256, n_init=1, max_iter=300, random_state=42)` is fit on
  the fit encoder latents only.
- The independent centers are matched to the Phase 1 L1 codebook centers by
  `linear_sum_assignment` on the 256x256 center-distance matrix. The aligned
  center at Phase 1 index `l` is the independent center assigned to `l`.
- Diagnostic records the permutation, both center SHA-256 values, and the
  nearest-neighbor agreement of aligned centers with `base_l1` on the fit split.
- The Phase 1 encoder is frozen; limitation recorded.

## D2: marginal-scale eta

- Pre-pass over crossing eval graph edges (same swap delta definition as the
  solver):
  `eta = median |delta_dist| / median |delta_cut|`, using nonzero samples.
- No fit interpolation, no scan, no tuning.

## Solver (unchanged from v59b)

- One lexicographic pass over graph edges; strict decrease; each item at most
  once; no ICM, no capacity, no sweeps.
- Only eval items move; fit items stay at Phase 1 labels; pair swaps preserve
  every bucket count.

## Null and p-value

- Three fixed seeds `(42, 43, 44)`; 200 global and 200 within-degree-stratum
  permutations per seed; 1,200 controls per scheme pair.
- `p = (1 + #{control cut reduction >= observed}) / (1 + 1,200)`.
- `advantage = observed cut reduction - max(control cut reduction)`.
- `degree_jaccard = max Jaccard(moved_observed, moved_degree_control)`.
- `degree_controls_nondegenerate`: the degree-matched moved sets must not all be
  the same set (the v59b 600/600 identity failure).

## Gates

All five must hold:

1. `reassigned in [0.03, 0.10]`;
2. `advantage >= 0.02`;
3. pooled `p < 0.05`;
4. `degree_jaccard <= 0.80`;
5. degree controls are not all identical (nondegenerate null).

Any failure closes the Forman/L1 prefix path; no tuning or re-run.
