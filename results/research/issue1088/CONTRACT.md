# Issue #1088 contract - m4-v2 implementation (no training)

## New candidate

`stage2_RQ-VAE/TIGER_2018_graphm4_v2_l3bias005_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphm4_singlecard_calib_rq`.

## Mechanism

Identical to m4-v1 except the L3 bias strength:

```
bias_ij = -lambda3 * ||ctx_i - c_j||^2 / mean_k ||ctx_i - c_k||^2
lambda3 = 0.05
```

- v26 L1 prior: strength 0.1, unchanged.
- m4 `T_on` / `K_geo`: `TARGET_GAIN=0.1`, m4 `issue553` calibration, unchanged.
- L3 wrapper only `vq_layers[2]`; `ctx_i` from the m4 kernel neighbourhood.
- one gate; `g=0`/all-zero curvatures: Phase-1 target bitwise, no wrappers.
- no L3 residual loss, no token/usage/trigram, no post-hoc, no per-motif branch.

## Frozen inputs

| input | SHA |
|---|---|
| `issue495/motif_sq_coords.npz` | `adda84ae5a0f52efb3d79d4c8c55a54e70e4a587d4bd98b6be14ac382834d007` |
| `issue553/motif_m4_curvdiff_coords.npz` | `b04467a7f294c618e5d76d05da7bec3ef349884d3ad179d29b8667af73df27bd` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b` |

## Tests

g=0/c=0 bitwise; active wrappers at 0.1/0.05; L1/L2 target unchanged; identity;
source scan; five mutations; export-load; model 4/4; candidate suite.
