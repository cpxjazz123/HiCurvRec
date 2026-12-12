# Issue #1080 report - v34 delayed L3 residual

## Delivered

- New candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_v34_l3guard_rq`, copied file-by-file
  from `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- Ported pure-manifold `K_geo` / `W' = W o K_geo` / weighted diffusion target and
  the fixed-scaled L3 residual from the audited v33fix path.
- The only new training control is `L3_TARGET_START_EPOCH = 500`.
  Epochs 1-499 never call `model(..., return_quantized=True)`, never compute the
  L3 loss, and never enter its autograd path. Epochs 500-1000 use strength 0.01.
- No `V26` path, no graph-curvature fallback, no per-motif branch.

## Verification

| check | result |
|---|---|
| candidate tests | **80 passed** |
| `model/*.py` | 4/4 byte-identical to baseline |
| copy manifest | 2 changed, 3 added, 0 removed, model identical |
| `g=0` | bitwise Phase-1, residual 0, digest `e3aa6819...` |
| `c=0, gain=0.1` | bitwise Phase-1, residual 0, digest `e3aa6819...`, kernel all 1 |
| ON | coords differ, residual nonzero, digest `f40df2b4...` |
| `K_geo` | `[0.9048374, 1.1050937]`, positive, symmetric, zero diagonal, 7,156 edges |
| Phase A gradient | all L3 codebook grads `None` |
| Phase B gradient | L3 codebook `0.0144827`, L1/L2 `None` |
| export smoke | state-dict round-trip equal |
| training | none (forbidden by #1080) |

## Boundary

No Stage2/SID/Stage3/Stage4/R2 was run. A run authorization is separate.
