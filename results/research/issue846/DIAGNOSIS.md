# Issue #846 DIAGNOSIS — K_geo v23 directed FFL port

## 1. Regime isolation

| quantity | value |
|---|---|
| curvatures | `0.60001 / 0.37524 / 0.60175 / 0.29419` |
| asymmetry `alpha` | **`0.0`** |
| anisotropy | `0.291017` → score transition `w = 1` |
| gate | `0.0` |
| effective weights | abs `0.0`, norm `0.5`, local `1.0` (v9 score) |
| gain | `0.198030` |

With `w = 1` the amplitude is `tanh(z)` and the alpha-gated centering is inert; the local-weight
blend at `alpha = 0` is exactly the signed v20/v9 weights. The v23 formula differs from v20 only
by `z_bal = z − alpha·q50(z)`, which at `alpha = 0` subtracts zero.

## 2. Target and comparison

| item | v23 = v20 #826 = v9 #774 |
|---|---|
| target sha | `e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd` |
| valid / FFL edges | `6,883 / 71,310` |
| kernel min / max / mean | `0.820345 / 1.195005 / 0.965694` |
| enhanced share | `0.410630` |
| effective rank | `4.240253` |
| Procrustes vs v20 | **2.356e-15** |
| Procrustes vs v9 | **2.356e-15** |
| Procrustes vs v18 #822 | `0.058336` |

The v23 target arrays/sha are bit-identical to the frozen v20 #826 target (and the v9 #774
target); the directed adjacency stays asymmetric with no self-loops, and the v20/v9 target is
fully preserved.

## 3. Five-motif isolation

v23 differs from v22 only by the alpha-gated centering. On the wedge (`alpha=1`) unchanged; on
graphm3 (`alpha=0`) exactly v13; on graphrecip (`alpha≈7.6e-8`) numerically v18; on graphm4
(`w=1`) and graphffl (`w=1`) the centering is inert. Graphffl is the fifth and final motif.

## 4. Verdict

Zero-tuning directed port: all constants unchanged; only the `issue600` calibration and
`GF.ffl_adjacency` rebound. graphffl v23 is bit-identical to v20 #826 / v9 #774, so the next
authorized run should reproduce the v20/v9 result (2,437) rather than v18's 2,306. No training was
started.
