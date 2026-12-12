# Issue #1082 report - v35 gated v26 L1 + L3

## Delivered

- New candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_v35_l1gate_l3_rq`, copied from
  `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- v26 two-scale L1 prior (`v26_l1assign.py`) and the audited pure-manifold
  `K_geo` / weighted diffusion / L3 residual are both installed behind one gate.
- `gate=0` for `g=0` or `all(c)=0`: no v26 L1 wrapper, L1 strength 0, L3 residual 0.
- `gate=1`: L1 strength 0.1, L3 residual strength 0.01; no per-motif branch.

## Verification

| check | result |
|---|---|
| candidate tests | **80 passed** |
| model | 4/4 byte-identical to baseline |
| gate | g0=0.0, c0=0.0, ON=1.0 |
| g0/c0 coords | bitwise Phase-1; residual 0; digest=frozen |
| ON | coords differ; residual nonzero; digest `f40df2b4...` |
| K_geo | `[0.9048374, 1.1050937]`, positive, symmetric, zero diagonal |
| v26 L1 weights | 230,728 edges; fingerprint `fdacc0e59ca18392be659907`; range `[0.846898, 1.195617]` |
| L1 at g0/c0 | strength 0, wrapper not installed |
| L1 at ON | `L1GraphBiasVQ` installed; strength 0.1 |
| export | ON state round-trip restores `L1GraphBiasVQ` |
| training | none (forbidden by #1082) |

## Boundary

No Stage2/SID/Stage3/Stage4/R2. Run authorization is separate.
