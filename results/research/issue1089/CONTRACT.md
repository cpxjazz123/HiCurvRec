# Issue #1089 contract - m4 L3 residual implementation (no training)

## New candidate

`stage2_RQ-VAE/TIGER_2018_graphm4_v2_l3residual_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphm4_singlecard_calib_rq`.

## Mechanism

```
K_geo = m4 #553 kernel
W' = W_m4 o K_geo
T_on = diffusion32(W')
r = T_on - T_phase1          # valid rows only
r *= 1 / max|r_valid|        # fixed peak scale
loss_L3 = 0.01 * MSE(embed_code(L3 index), r)
```

- v26 L1 prior: strength **0.05** (issue comment update), unchanged otherwise.
- L1/L2 target remains Phase-1 bitwise.
- No L3 additive bias, no token/usage/trigram, no post-hoc, no per-motif branch.
- Single gate: `g=0` or all-zero curvatures -> `r=0`, L1 wrapper not installed,
  Phase 1 target bitwise.
- Residual is training-only; it is not in the model state or export.

## Frozen inputs

| input | SHA |
|---|---|
| `issue495/motif_sq_coords.npz` | `adda84ae5a0f52efb3d79d4c8c55a54e70e4a587d4bd98b6be14ac382834d007` |
| `issue553/motif_m4_curvdiff_coords.npz` | `b04467a7f294c618e5d76d05da7bec3ef349884d3ad179d29b8667af73df27bd` |
| `assets/behavior_graph_2018/undirected.npz` | `21307d052cf828eb9d26bfaa17da8eae885781f70723191c522986e2db5d6b3b` |

## Tests

g=0/c=0 bitwise and zero residual; L1 0.05 active; L1/L2 target unchanged;
residual loss gradients; no L3 bias; identity; source scan; five mutations;
export-load; model 4/4; candidate suite.
