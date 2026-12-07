# Issue #837 DIAGNOSIS — K_geo v22 on graphm3 (triangle motif)

## 1. Port: formula unchanged, only calibration + triangle closure rebound

`K_geo v22` (#834) is ported verbatim: the same constants (`ABS=2.0`, `NORM=0.5`,
`LOCAL=0.2`, `TRANSITION_LOW=0.265`, `AFFINE=(-0.27813, 0.26995)`, envelope
`[-4.51394, 0.50510]`, `WEDGE_GAIN_REF=0.40509`), the same score/amplitude/gate/transition, and
the local-weight blend

```
w_k = (1-alpha) c_k/Σ|c| + alpha |c_k|/Σ|c|
```

Only `graphm3`'s frozen calibration (`issue572/motif_tri_curvdiff2_coords.npz`) and the
undirected triangle-closure adjacency `(A^2)⊙A` are rebound. No constant or branch is tuned.

## 2. Regime isolation (alpha = 0)

| quantity | value |
|---|---|
| curvatures | `0.59175 / 0.54326 / 0.51091 / 0.38134` (all positive) |
| negative mass / asymmetry `alpha` | `0.0 / 0.0` |
| anisotropy | `0.15380 < 0.265` → score transition `w = 0` |
| gate | `0.0` |
| effective weights | abs `2.0`, norm `0.5`, local `0.2` (signed local weights) |
| amplitude branch | v20 balanced `f_bal = cap·u/(cap+|u|)` with median-centred score, `cap = 0.40509/g` |
| gain | `0.160922` |

So the m3 port runs the v20 balanced branch exactly; the wedge blend is inactive
(`alpha = 0`), and the all-positive condition makes the signed and unsigned local weights
identical.

## 3. Target and kernel

- target `228f3bf42e7545cc369fade0d171a86912931bda69b2100c95d282dfe75c9cdc`, valid `7,852`,
  triangle edges `146,894`.
- kernel `min 0.697569`, `q50 1.0`, `max 1.169425`, `mean 0.987123`,
  `enhanced_share 0.49999`.

## 4. Comparison with the frozen graphm3 references

| reference | Procrustes vs v22 | effective rank (top target) | kernel min / mean / max |
|---|---|---|---|
| v13 #796 | **0.008136** | 31.343 | 0.69749 / 0.98118 / 1.16527 |
| v7 #761 | 0.148058 | 31.254 | 0.85517 / 0.99081 / 1.12386 |
| #579 | 0.406003 | 31.173 | 1.00006 / 1.05006 / 1.09407 |

v22 spectrum: effective rank `31.345`, top-5
`[1.484776, 1.272518, 1.249986, 1.249968, 1.249928]` — essentially v13's
`[1.484771, 1.272241, 1.249985, 1.249966, 1.249923]` (top-5 differences ≤ `2.8e-4`).

## 5. Verdict

The v22 port is **near-isometric to v13** (Procrustes `0.00814`, spectrum identical to 1e-4),
confirming that the v20 balanced branch and the v22 blend coincide on an all-positive motif;
it remains `0.406` from the #579 target and `0.148` from v7, i.e. the migration does not
reproduce the #579 edge assignment. No training, no tuning, no motif branch/lookup/double
kernel; zero curvature is exactly `K ≡ 1`, and `model/*.py` is unchanged.
