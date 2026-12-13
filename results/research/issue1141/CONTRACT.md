# Issue #1141 contract - curvature-weighted L1 prefix partition

## Mode and scope

- `INFRA_MODE = FROZEN`; implementation + unit tests + offline diagnostic only.
- No Stage2/SID/Stage3/Stage4/R2, no replay, no training, no tuning.
- Phase 1 target arrays are untouched; only the exported L1 prefix may change.

## Fixed inputs

- Canonical forward graph `assets/behavior_graph_2018/forward.npz`,
  SHA `775f99b7...`; reciprocal graph `A=B⊙B^T`; 2,052 degree>0 nodes;
  3,578 edges.
- Phase 1 target `results/research/issue956/graphrecip_k64_base_coords.npz`,
  SHA `e0bb9189...`, digest `49c1d01c...`, valid 2,052.
- Phase 1 SID `results/stage2_RQ-VAE/TIGER_2018_graphrecip_k64_base_rq/item_sids.json`.

## Curvature and cut cost

For each reciprocal edge `(i,j)`:

```text
F_ij   = 4 - d_i - d_j + 3 T_ij
F_orth = F_ij - mean{F : (min(d_i,d_j), max(d_i,d_j)) identical}
Fhat   = F_orth / mean|F_orth|
z      = (Fhat - mean(Fhat)) / std(Fhat)
c_ij   = exp(clip(z, -3, 3))
```

- Positive (triangle-like) curvature has a high cut cost; negative (tree-like)
  curvature has a low cut cost.
- `F_orth` removes the degree term within a degree stratum; on the frozen graph
  `rho(c, d_i+d_j) = 0.051238`, below the required 0.3.
- The clip is a fixed numerical bound; the clipped share is 0.029067.

## L1 objective and update

```text
E(a) = sum_i ||z_i - C[a_i]||^2
     + eta * sum_{i<j, a_i != a_j} c_ij
eta  = mean_i min_k ||z_i - C[k]||^2 / mean_{i<j} c_ij
```

- `eta` is data-derived and closed-form; no scalar is scanned.
- The minimiser is approximated by deterministic Gauss-Seidel ICM in ascending
  item order from the Phase 1 argmin partition.
- Every accepted move strictly decreases `E`; ties go to the smaller code.
- Capacity is the largest Phase 1 L1 bucket; a move may not exceed it or empty
  a non-empty bucket.
- Only L1 labels change. L2/L3 tokens are byte-identical to the trained values.

## Zero flow

- `eta=0` returns the Phase 1 L1 labels bitwise.
- Constant curvature, including all `F_orth=0`, sets `c=0` and returns the
  Phase 1 L1 labels bitwise.
- With `gate=True`, a run whose reassigned fraction is below 0.03, above 0.10,
  or whose cut reduction is below 0.05 returns the Phase 1 L1 labels. These are
  pre-registered acceptance gates, not assignment parameters.

## Code boundary

- Tree `stage2_RQ-VAE/TIGER_2018_graphrecip_v59_l1curv_rq`, copied from
  `stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- `model/__init__.py`, `model/layers.py`, `model/model.py` byte-identical.
- `model/utils.py` differs only by `random_state = 42` in `kmeans()`.
- Codebooks `(256,256,256)`; `K=256`.
