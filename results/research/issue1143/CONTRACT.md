# Issue #1143 contract - v59b exact pair-swap pre-check

## Mode and scope

- `INFRA_MODE = FROZEN`; implementation, unit tests and one offline pre-check.
- No Stage2/SID/Stage3/Stage4/R2, no new training directory, no tuning, no
  repeated seed for a mechanism run.

## Fixed inputs

- Forward graph `assets/behavior_graph_2018/forward.npz`,
  SHA `775f99b7...`; reciprocal graph `A=B⊙B^T`; 2,052 valid nodes.
- Phase 1 SID `results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json`.
- Phase 1 checkpoint
  `results/stage2_RQ-VAE/_runs/stage2_5d6f645f1df544c6b4034c1e818481a0/TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth`,
  SHA `47f0ab77...`; its L1 column equals the Phase 1 SID exactly.
- Phase 1 target `results/research/issue956/graphrecip_k64_base_coords.npz`,
  SHA `e0bb9189...`; unchanged.
- Train frame `results/stage0_build_parquet_2018/train.parquet`.

## Curvature and cut cost

```text
F_ij   = 4 - d_i - d_j + 3 T_ij
F_orth = F_ij - mean{F : (min d_i,d_j, max d_i,d_j) identical}
Fhat   = F_orth / mean|F_orth|
w_ij   = exp(-|Fhat_ij|)
c_ij   = 1 - w_ij
```

`Fhat` is the dimensionless form; raw `F_orth` would underflow the exponential.
On the frozen graph `rho(c, d_i+d_j)=0.320686`; this is reported as a limitation,
not used as a gate here. Constant curvature (including all-zero) gives `c=0`
and returns the Phase 1 labels bitwise.

## Independent cost model (M2 correction)

- Valid items are ordered by first occurrence row in the train frame, ties by
  item id; the first 1,026 are `fit`, the last 1,026 are disjoint `eval`.
- `KMeans(n_clusters=256, n_init=1, max_iter=300, random_state=42)` is fit on
  the **fit encoder latents only**. Phase 1 L1 buckets are never used to build
  centers.
- Phase 1 encoder is frozen. Limitation recorded: the encoder itself was
  trained on all items.
- Center SHA `b588cf19...`; split SHA `915d5751...`.

## Solver (M1 correction)

- `eta = mean_{fit i} min_k ||z_i-C[k]||² / mean_e c_e = 0.0236572420`.
- One lexicographic pass over graph edges; a swap is accepted only when
  `delta_dist + eta * delta_cut < -1e-12 * scale`.
- Each item moves at most once; only eval items move; fit items stay at Phase 1.
- No ICM, no capacity, no sweeps; pair swaps preserve every bucket count.

## Null and p-value

- Three fixed seeds `(42, 43, 44)`.
- 200 global and 200 within-degree-stratum permutations per seed; 1,200 pooled
  controls per scheme pair.
- `p = (1 + #{control cut reduction >= observed}) / (1 + 1200)`.
- `advantage = observed cut reduction - max(control cut reduction)`.
- `degree_jaccard = max Jaccard(moved_observed, moved_degree_control)`.

## Gates

All four must hold: `reassigned in [0.03,0.10]`, `advantage >= 0.02`,
`p < 0.05`, `degree_jaccard <= 0.80`. Any failure closes the Forman/L1 prefix
path; no tuning or re-run.

## Code boundary

- Tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v59b_pairswap_rq`, copied from the
  Euclidean k64 base.
- `model/__init__.py`, `model/layers.py`, `model/model.py` byte-identical;
  `model/utils.py` differs only by `random_state = 42`.
- Codebooks `(256,256,256)`; only L1 column can change.
