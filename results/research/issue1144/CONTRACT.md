# Issue #1144 contract - v59c aligned signed pair-swap

## Mode and scope

- `INFRA_MODE = FROZEN`; implementation, unit tests and one offline pre-check.
- No Stage2/SID/Stage3/Stage4/R2, no new training directory, no tuning.

## Fixed inputs

- Forward graph `assets/behavior_graph_2018/forward.npz`,
  SHA `775f99b7...`; reciprocal graph `A=B⊙B^T`; 2,052 valid nodes.
- Phase 1 SID `results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json`.
- Phase 1 checkpoint
  `results/stage2_RQ-VAE/_runs/stage2_5d6f645f1df544c6b4034c1e818481a0/TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth`,
  SHA `47f0ab77...`; its L1 column matches the Phase 1 SID exactly.
- Train frame `results/stage0_build_parquet_2018/train.parquet`.

## D3: signed orthogonal cut cost

```text
F_ij   = 4 - d_i - d_j + 3 T_ij
F_orth = F_ij - mean{F : (min d_i,d_j, max d_i,d_j) identical}
Fhat   = F_orth / mean|F_orth|
z      = (Fhat - mean(Fhat)) / std(Fhat)
c_ij   = exp(clip(z, -3, 3))
```

Positive curvature is expensive to cut; negative curvature is cheap. Constant
curvature (including all-zero) gives `c=0` and Phase 1 labels bitwise.
`assert_degree_orthogonal` requires `|rho(c, d_i+d_j)| <= 0.3`; measured
`0.051238`.

## D1: independent centers and Hungarian alignment

- First-occurrence split: first 1,026 valid items `fit`, last 1,026 `eval`;
  disjoint; split SHA `915d5751...`.
- `KMeans(n_clusters=256, n_init=1, max_iter=300, random_state=42)` on fit
  encoder latents only.
- Independent centers are matched to the Phase 1 L1 codebook centers
  (256x256 distance matrix) by `linear_sum_assignment`; `aligned[phase_index]`
  is the independent center assigned to that Phase 1 index.
- The Phase 1 encoder is frozen; limitation recorded.
- Fit nearest-neighbor agreement after alignment: `0.129630` (random
  `1/256 = 0.003906`); permutation length 256, unique 256.

## D2: marginal-scale eta

Pre-pass over crossing eval graph edges using the same swap delta as the
solver:

```text
eta = median |nonzero delta_dist| / median |nonzero delta_cut|
```

Measured `eta=0.0676875188`, `delta_dist` median `0.0676875188` (165 samples),
`delta_cut` median `1.0` (53 samples). No fit interpolation, no scan.

## Solver

- One lexicographic pass over graph edges; strict decrease; each item at most
  once; no ICM, no capacity, no sweeps.
- Only eval items move; fit items stay at Phase 1 labels; pair swaps preserve
  every bucket count.

## Null and p-value

- Seeds `(42,43,44)`; 200 global and 200 within-degree-stratum permutations per
  seed; 1,200 controls per scheme pair.
- `p = (1 + #{control cut reduction >= observed}) / (1 + 1,200)`.
- `advantage = observed cut reduction - max(control cut reduction)`.
- `degree_jaccard = max Jaccard(moved_observed, moved_degree_control)`.
- `degree_controls_nondegenerate`: distinct degree moved sets > 1.

## Gates

`reassigned in [0.03,0.10]`, `advantage >= 0.02`, `p < 0.05`,
`degree_jaccard <= 0.80`, and nondegenerate degree controls. Any failure closes
the Forman/L1 prefix path; no tuning or re-run.

## Code boundary

- Tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v59c_alignswap_rq`, copied from the
  v59b tree; `pairswap.py` and trainer wiring updated.
- `model/__init__.py`, `model/layers.py`, `model/model.py` byte-identical;
  `model/utils.py` differs only by `random_state = 42`.
- Codebooks `(256,256,256)`; only L1 column can change; L2/L3 bitwise unchanged.
