# Issue #805 diagnosis — K_geo v15: signed curvature block weights and the rho gate

Frozen calibrations: graphwedge `issue572` (`rho=1.000`), graphm3 `issue572` (`rho=0`), graphm4
`issue553` (`rho=0`), graphrecip `issue729` (`rho=5.2478`, `c = [-0.9943, -0.9941, +0.4974, +0.1855]`,
sha256 `901f4a83…`). One kernel function (`v15_kernel` in `diagnose.py`, no motif argument) is evaluated
with each motif's own calibration, `c_ref` and adjacency. Machine output: `DIAGNOSIS.json`,
`DIAGNOSIS.log`.

## 1. The v15 change

```
alpha   = rho * exp(1 - rho)                          unchanged v14 regime weight
z       = 2.0 s_abs + 0.5 s_global + lw(rho) * s_local
s_local = sum_k (c_k / Σ|c|) (1 - r_k)                 **signed** block weights (was |c|/Σ|c|)
lw(rho) = 0.2 + 0.8 * (1 - exp(-max(rho-1, 0)^2))
```

The gate is exactly `0` at the three reference calibrations (graphm3/graphm4 `rho=0`, graphwedge
`rho=1`) and saturates at graphrecip (`rho=5.2478`); it contains no fitted constant and only uses the
published `A_ref`. Everything else — `D_full`, the median-centred balanced map, `cap = g_wedge/g`, the
frozen v11 asymmetric envelope, `g_eff` — is v14.

## 2. Four motifs, one formula

| motif | rho | alpha | lw | kernel min/q25/q50/q75/max | mean | enhanced | Procrustes |
|---|---|---|---|---|---|---|---|
| graphwedge | 1.000 | 1.000 | 0.200 | 0.1606/0.4641/0.7466/0.8925/1.1606 | 0.6714 | 5.0% | **0.04347 vs v11** |
| graphm3 | 0.000 | 0.000 | 0.200 | 0.6976/0.9060/1.0000/1.0739/1.1694 | 0.9871 | 50.0% | **0.00814 vs v13** |
| graphm4 | 0.000 | 0.000 | 0.200 | 0.7914/0.9473/1.0000/1.0796/1.1916 | 1.0149 | 50.0% | **0.04252 vs v11** |
| **graphrecip** | 5.248 | 0.07502 | **1.000** | 0.6186/0.8211/0.9891/1.1481/1.3412 | 0.9818 | **49.39%** | 0.48379 vs v14; 0.72863 vs v9 |

All three fidelity constraints hold (`< 0.05`). graphm3 and graphm4 are unchanged because the signed
weights equal the absolute weights on all-positive manifolds and the gate is closed at `rho=0`;
graphwedge changes only by the signed negative block (`w = -0.1418` instead of `+0.1418`), which stays
inside the 0.05 bar.

## 3. graphrecip: the mixed-curvature ordering

| field | min | q25 | q50 | q75 | max | mean | std | enhanced |
|---|---|---|---|---|---|---|---|---|
| v9 (tanh, signed local) | 0.6261 | 0.7991 | 0.9771 | 1.3837 | 1.5967 | 1.0706 | 0.3192 | 47.79% |
| v14 (abs local, 0.2) | 0.6391 | 0.8033 | 0.9875 | 1.1278 | 1.3081 | 0.9652 | 0.1771 | 49.02% |
| **v15 (signed local, 1.0)** | **0.6186** | **0.8211** | **0.9891** | **1.1481** | **1.3412** | **0.9818** | **0.1802** | **49.39%** |

**Ordering vs v9:** edge-field Pearson `-0.6884 → -0.0684`, Spearman `-0.6024 → +0.0071` — v14's
field was strongly *anti-ordered* against v9 (the unsigned negative blocks inverted the mixed-curvature
ordering); v15 removes that inversion. Target-space Procrustes vs v9 improves `0.8209 → 0.7286`, and vs
v14 is `0.48379` (a materially new target). The v9 target is still not reproduced (v9 lacks the
`2·s_abs` term and uses a different global map), so this is alignment of the local ordering, not
replication.

Weighted-adjacency diffusion spectrum (rank 32): top-10 `1.39103, 1.28576, 1.27588, 1.26574, 1.25845,
1.25226, 1.24856, 1.23760, 1.23210, 1.22980`; effective rank `31.9472` (v14 `31.9402`). Full rank; the
change is in edge weighting, not a degenerate collapse.

## 4. Hard invariants

- `sum|c| == 0` or `g == 0` → `K ≡ 1` and `build_target` takes `GR.build_arrays` bit-identically.
- `c → 0` from both signs and `g → 0+` converge to `K = 1`; the gate is continuous
  (`max(rho−1,0)²` has zero derivative at `rho=1`) and exactly 0 on `rho ≤ 1`.
- `K > 0` finite, `setdiag(0)`, `(out - out.T).nnz == 0`, weights follow the stored, non-canonical CSR
  order.
- No motif branch, no `.npz` lookup, no `K_- * K_+`, no `+1` head.
