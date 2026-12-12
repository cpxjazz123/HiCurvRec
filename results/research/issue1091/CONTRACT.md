# Issue #1091 contract - recip v37 implementation (no training)

## New candidate

`stage2_RQ-VAE/TIGER_2018_graphrecip_v37_l1low_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

## Mechanism

- v26 two-scale L1 prior: strength **0.05** (changed from v36's 0.1).
- Pure-manifold recip kernel: `issue956` target, `issue729` calibration,
  `K_geo`/`W'`/`T_on`.
- L3 curvature-neighbourhood additive bias: lambda3=0.1, only `vq_layers[2]`.
- One gate; `g=0`/all-zero curvatures leaves both wrappers uninstalled and the
  Phase-1 target bitwise.
- No L3 residual loss, no token/usage/trigram, no post-hoc, no per-motif branch.

## Frozen inputs

| input | SHA |
|---|---|
| `issue956/graphrecip_k64_base_coords.npz` | `e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23` |
| `issue729/motif_recip_mixed_coords.npz` | checked by `geokernel_v36_recip.load_calibration` |
| recip forward graph | checked by `graphrecip.load_forward` |

## Tests

g=0/c=0 bitwise and no wrappers; L1 0.05/L3 0.1 active; L1/L2 target unchanged;
identity; source scan; five mutations; export-load; model 4/4; candidate suite.
