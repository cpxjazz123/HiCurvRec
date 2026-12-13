# Issue #1148 contract - v60 frozen-L1 curvature shape modulus (Stage-2 only)

INFRA_MODE = FROZEN. Contract frozen before the final audit. No Stage2/SID/
Stage3/Stage4/R2 training; only the one-step gradient test runs the optimizer.

## Fixed inputs

| item | value |
|---|---|
| graph | `assets/behavior_graph_2018/forward.npz`, SHA `775f99b7...` |
| Phase-1 Stage-2 checkpoint | `_runs/stage2_e470.../result/rqvae_best.pth`, SHA `d4b70223...` |
| candidate tree | `stage2_RQ-VAE/TIGER_2018_graphrecip_v60_shape_rq` |
| model files | 4/4 byte-identical to `baseline/TIGER_2018_beh_rq/model` |

## Mechanism

- `z0 = E_phi0(x)` and `q1 = C1[KMeans(z0)]` come from the frozen Phase-1
  encoder/codebook; the L1 token sequence is fixed.
- A trainable copy `z = E_phi(x)` is initialized from the same checkpoint.
  `r = z - q1`; only L2/L3 quantize `r`; codebooks are `(256,256,256)`.
- The readout `head(r)` has one output; it never sees `q1` or the cumulative
  quantized vector. The L1 codebook is unused by the forward and receives no
  gradient.

## Curvature shape modulus (scalar per item)

```text
A      = B ⊙ B^T
d_i    = sum_j A_ij
T_ij   = (A A)_ij                       on edge {i,j}
F_ij   = 4 - d_i - d_j + 3 T_ij
F_orth = F_ij - mean{F : (min d_i,d_j, max d_i,d_j) identical}
w_ij   = exp(-|F_orth_ij| / mean|F_orth|)
L_C    = D_C - A_C ⊙ w_C
u_C    = eigenvector of the largest non-zero eigenvalue of L_C
spread_C = std(F_orth on edges inside C)
beta_C = spread_C / (1 + spread_C)
P0_C   = 11^T / n_C
Delta_C = beta_C * (I - P0_C) u_C
```

`u_C` is length `n_C`; `Delta_C` is a scalar target per node, normalized to
unit norm after centering; sign is fixed by the largest-magnitude entry. The
loss is Huber `head(r)` vs `Delta_C`, with the frozen 500→1000 ramp (cap 0.02).

## Required invariants

1. `P0_C Delta_C = 0`; Laplacian row sums zero.
2. Constant curvature, including all-zero: `w=1`, `spread=0`, `beta=0`,
   `Delta=0`; target/output bitwise Phase 1.
3. After a test optimizer step, L1 tokens equal the frozen Phase-1 tokens;
   frozen parameters and the trainable L1 codebook have `grad is None`.
4. Model files 4/4 unchanged.

## Pre-empty gate

`PASS` unless max `||Delta|| < 1e-6` or at least 95% of components have
`beta_C=0`. Any `EMPTY` result forbids a real run. This issue is 禁训 even on
PASS; future Stage-2 execution requires separate authorization.
