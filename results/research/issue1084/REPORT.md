# Issue #1084 report - v36 L3 curvature assignment bias

## Delivered

- New candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_v36_l3bias_rq`, copied from
  `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- v26 two-scale L1 prior (strength 0.1) plus an L3-only additive cost bias:
  `ctx_i = weighted mean_{j in N(i)} T_on[j]`,
  `bias = -lambda3 * d2(ctx_i, code_j) / mean_j d2`, `lambda3 = 0.1`.
- No L3 residual loss. The bias is installed only on `vq_layers[2]`.
- One gate: `g=0` or `all(c)=0` leaves L1 and L3 wrappers uninstalled, Phase 1 bitwise.
- L3 bias buffers are non-persistent, so they do not enter the exported checkpoint.

## Verification

| check | result |
|---|---|
| candidate tests | **75 passed** |
| model | 4/4 byte-identical to baseline |
| gate | g0 0.0, c0 0.0, ON 1.0 |
| g0/c0 | Phase-1 bitwise, residual 0, digest=frozen |
| ON coords | differ; target digest `f40df2b4...` |
| L1 weights | 230,728 edges; fingerprint `fdacc0e5...` |
| L3 context | 2,052 rows; finite; fingerprint `8e110c23...` |
| L3 wrapper | only layer 2; strength 0.1 |
| L3 state_dict | no context keys |
| export smoke | L1 reloaded; L3 bias remains training-only |
| training | none (forbidden by #1084) |

## Boundary

No Stage2/SID/Stage3/Stage4/R2.
