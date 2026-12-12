# Issue #1093 contract - recip v38 two-hop diffusion (no training)

## New candidate

`stage2_RQ-VAE/TIGER_2018_graphrecip_v38_twohop_rq`, copied from
`stage2_RQ-VAE/euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.

## Mechanism

```
K_ij = K_geo(c_i,c_j,g) > 0       # issue729 calibration only
gate = 0 if g=0 or all(c)=0 else 1
W1 = W o K
W2 = sym(W1 @ W1); diag(W2)=0
W' = W1 + gamma * gate * W2; gamma=0.5
W' = sym(W'); diag(W')=0; W' = W' / max(W')
T_on = diffusion_coordinates(W', rank=32, seed=42)
```

`g=0`/zero curvature: gate=0, W2=0, `T_on` is the frozen Phase-1 target
bitwise; `T_on` replaces the target for all L1/L2/L3 codebook supervision.

No L1 prior, L3 additive bias, L3 residual, token/usage/trigram, post-hoc or
per-motif branch; residual/paths are not used at inference or export.

## Frozen inputs

| input | SHA-256 |
|---|---|
| `issue956/graphrecip_k64_base_coords.npz` | `e0bb9189e6db2dfa755770a63efec0e61ee915ad0f1a6cf2cc0b015994cf6f23` |
| `issue729/motif_recip_mixed_coords.npz` | `901f4a83b759075e5d3d4e03dfd20d2b7292e23cadc6d69f859eec600d970c2e` |
| recip forward graph | `775f99b72897e3b3045d81b31fc0432f5e936da2aec3b1eb67524ba6267ba0fc` |

## Tests

g=0/c=0 bitwise; two-hop active and normalized; symmetry/positivity; long-range
edge growth; source scan; five mutations; export-load; model 4/4; candidate
suite.  No Stage2/SID/Stage3/Stage4/R2.
