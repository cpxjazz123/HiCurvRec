# Issue #843 DIAGNOSIS — K_geo v23 on graphrecip

## 1. Regime isolation

| quantity | value |
|---|---|
| curvatures | `-0.99433 / -0.99415 / 0.49744 / 0.18547` |
| asymmetry `alpha` | **`7.6490523e-8`** |
| anisotropy | `0.515873` → score transition `w = 1` |
| gate | `0.9999999854` (≈1) |
| effective weights | abs `0.0`, norm `0.5`, local `1.0` (v9 score) |
| gain | `0.468278` |

With `w = 1` and gate ≈ 1 the amplitude is `tanh(z)`; the alpha-gated centering
(`z_bal = z − alpha·q50(z)`) is inert at `alpha ≈ 7.6e-8`, and the local-weight blend
`(1−alpha)·c/Σ|c| + alpha·|c|/Σ|c|` differs from the v18 signed weights by at most `~1.5e-7`.

## 2. Target and comparison

| item | v23 | v18 #815 | #729 Stage-1 |
|---|---|---|---|
| target sha | `e662d6d1…` | — | — |
| valid / edges | `2,052 / 7,156` | 2,052 | 2,052 |
| Procrustes vs v23 | — | **1.926e-8** | 0.825032 |
| effective rank | `31.9534855124` | `31.9534855122` | 31.955446 |
| kernel min / max / mean | `0.626079 / 1.596720 / 1.070624` | v18 [0.6260, 1.5967] | — |
| enhanced share | `0.477921` | — | — |

Raw max difference vs v18 `2.98e-8`; coords `1.91e-6`; valid/item mapping identical. v23 is a
numerically indistinguishable port of v18 on graphrecip, as expected from the ~1e-7 blend.

## 3. Five-motif isolation

v23 changes only the centering rule relative to v22. On the wedge (`alpha=1`) it is exactly v22;
on graphm3 (`alpha=0`) it is exactly v13 (#840 measured 2,414); m4/ffl take `w=1` `tanh(z)` where
centering is irrelevant. graphrecip is the fourth motif, and its target moves by only `1.93e-8`.

## 4. Verdict

Zero-tuning port: all constants unchanged, only calibration (`issue729`) and the reciprocal
adjacency rebound. graphrecip v23 is numerically v18 (Procrustes `1.93e-8`, effrank `Δ 2e-10`), so
the next authorized run should track the v18 result (2,313) rather than the #729 Stage-1 target
(0.825 Procrustes away). No training was started.
