# Issue #1077 report - v33fix

## Delivered

- New candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_v33fix_l3target_rq`, copied
  file-by-file from `euclidean_5motif/TIGER_2018_graphrecip_k64_base_rq`.
- Pure manifold edge kernel `W' = W o K_geo`; weighted diffusion target; L3
  residual only.
- No graph-curvature source, no v26 L1 path, no matrix-PSD claim.
- Trainer keeps the frozen Phase-1 graph-coordinate loss for L1/L2 and adds
  `0.01 * MSE(L3 code embedding, residual)`.

## Verification

| check | result |
|---|---|
| candidate tests | **77 passed** |
| `model/*.py` vs baseline | 4/4 byte-identical |
| `g=0` vs Phase-1 | bitwise, residual zero |
| L1/L2 vs committed NPZ | `np.array_equal` true with ON |
| kernel | positive, bounded, symmetric, zero diagonal |
| target determinism | repeated propack builds same digest |
| L3-only gradient | L3 grad `0.0144827`, L1/L2 `None` |
| export round-trip | state dict equal |
| training | none (issue #1077 forbids Stage2/SID/Stage3/Stage4) |

## Boundary

This is an implementation fix, not a run.  A separate run authorization is
required for the repaired candidate.  The #1076 result remains a negative
result of the old (Forman) implementation and is not reused.
