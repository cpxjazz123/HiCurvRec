# Issue #808 diagnosis — K_geo v16: gated s_abs, tanh balance and the v9 limit

Frozen calibrations: graphwedge `issue572` (rho=1), graphm3 `issue572` (rho=0), graphm4 `issue553`
(rho=0), graphrecip `issue729` (rho=5.2478, sha256 `901f4a83…`). One kernel function
(`v16_kernel` in `diagnose.py`, no motif argument) evaluated with each motif's own calibration,
`c_ref` and adjacency. Machine output: `DIAGNOSIS.json`, `DIAGNOSIS.log`.

## 1. The v16 change

```
gate    = 1 - exp(-max(rho-1, 0)^2)     rho = negative_mass / A_ref
abs_w   = 2.0 * (1 - gate)              2.0 at rho<=1, ~0 at rho=5.248
lw      = 0.2 + 0.8 * gate
z       = abs_w s_abs + 0.5 s_global + lw s_local      s_local signed c/Σ|c|
amp     = (1-gate) f_bal(z_bal) + gate tanh(z)         f_bal = v13 median-centred map
m       = (1-alpha) amp + alpha m_asym                 alpha = rho*exp(1-rho), m_asym = v11 envelope
K       = exp(g_eff m)
```

At graphrecip `z` reduces to `0.5 s_global + s_local` — the v9 score — and `amp` becomes `tanh(z)`, the
v9 amplitude. The gate is exactly 0 at the three reference calibrations, so their formulas are the v15
ones (hence v11/v13). No new fitted constant.

## 2. Four motifs, one formula

| motif | rho | gate | abs_w | lw | kernel min/q25/q50/q75/max | mean | enhanced | Procrustes |
|---|---|---|---|---|---|---|---|---|
| graphwedge | 1.000 | 0 | 2.0 | 0.2 | 0.1606/0.4641/0.7466/0.8925/1.1606 | 0.6714 | 5.0% | **0.04347 vs v11** |
| graphm3 | 0.000 | 0 | 2.0 | 0.2 | 0.6976/0.9060/1.0000/1.0739/1.1694 | 0.9871 | 50.0% | **0.00814 vs v13** |
| graphm4 | 0.000 | 0 | 2.0 | 0.2 | 0.7914/0.9473/1.0000/1.0796/1.1916 | 1.0149 | 50.0% | **0.04252 vs v11** |
| **graphrecip** | 5.248 | 1 | **0.0** | **1.0** | 0.5940/0.8007/0.9688/1.3482/1.5692 | **1.0570** | **46.42%** | 0.72883 vs v15; **0.00748 vs v9** |

All three reference bars hold (`< 0.05`). At graphrecip the field correlates with v9 at
**Pearson 0.9999 / Spearman 1.0000** (max per-edge |ΔK| 0.0412) and the built target's Procrustes vs v9
is **0.00748 < 0.15**, while vs the v15 target it is 0.72883 (materially new). The residual gap to v9
comes only from the 7.5% asymmetric blend (`alpha = 0.075`); no extra knob was introduced to remove it.

## 3. Spectrum

Weighted-adjacency diffusion spectrum (rank 32): top-10 `1.38432, 1.29048, 1.27768, 1.27680, 1.25203,
1.24974, 1.24400, 1.24021, 1.23554, 1.23205`; effective rank `31.9531`. The target sits on the v9
amplitude scale (`[0.5940, 1.5692]`) with the small v11 blend and remains full-rank.

## 4. Hard invariants

- `sum|c| == 0` or `g == 0` → `K ≡ 1` and `build_target` takes `GR.build_arrays` bit-identically.
- `c → 0` from both signs and `g → 0+` converge to `K = 1`; the gate is continuous and exactly 0 on
  `rho ≤ 1`.
- `K > 0` finite, `setdiag(0)`, `(out - out.T).nnz == 0`, weights follow the stored, non-canonical CSR
  order.
- No motif branch, no `.npz` lookup, no `K_- * K_+`, no `+1` head.
