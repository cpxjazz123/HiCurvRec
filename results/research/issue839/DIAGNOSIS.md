# Issue #839 DIAGNOSIS — graphm3 v23: the regression is L3/full, not L2

## 1. Correcting the premise

The issue attributes the v22 regression to L2. The measurements do not support that:

| metric | v13 #797 | v22 #838 | Δ (v22−v13) |
|---|---:|---:|---:|
| Stage2 L2 collision | **0.437714** | **0.438218** | **+0.0005** |
| Stage2 L1 hard ER | 13.1725 | 13.5795 | +0.407 |
| L1 first-loss | 12,305 | **12,092** | **−213** |
| L2 first-loss | **8,279** | **8,270** | **−9** |
| L3 first-loss | **979** | 1,177 | **+198** |
| full-SID first-loss | **865** | 979 | **+114** |
| hits | **2,344** | 2,254 | **−90** |

L2 is not the regression (−9 first-losses, collision +0.0005); the regression is L3 (+198) and
full SID (+114), totalling +312, of which the L1/L2 gains (−222) offset all but the net −90.

## 2. The only v13↔v22 formula difference on m3

Both use the same calibration (`0.59175/0.54326/0.51091/0.38134`), gain `0.160922`, cap
`0.40509/g = 2.517`, balanced map `f_bal = cap·u/(cap+|u|)`, and the same score
(`2 s_abs + 0.5 s_global + 0.2 s_local`; all-positive → signed local = unsigned local). The sole
difference is the score centering:

```
v13:  u = z / robust_scale(z)
v22:  u = (z − q50(z)) / robust_scale(z)      (the v20 shell's median centering)
```

That tiny rotation (target Procrustes `0.008136`; spectrum identical to `1e-4`) is enough to move
the deep SID code boundaries: L3 and full first-losses rise by 312 while L1/L2 improve by 222.

## 3. K_geo v23

```
z_bal = z − alpha·q50(z),   alpha = clip(negative_mass / 0.1418421284, 0, 1)
```

The centering is gated by the *manifold asymmetry* only; no motif branch, no fitted constant.

| motif | regime | v23 effect |
|---|---|---|
| graphm3 | `alpha=0`, `w=0`, gate 0 | uncentered = **v13 exactly**: target sha `d9ae3212…`, arrays bitwise equal, Procrustes `2.2e-15` |
| graphwedge | `alpha=1`, `w=0` | `z − q50` = v22's branch, unchanged (v22 target `59a717cc…`) |
| graphm4 | `alpha=0`, `w=1` | `f_blend = tanh(z)`; centering irrelevant → v20 target unchanged |
| graphrecip | `alpha≈0`, `w=1`, gate 1 | `tanh(z)`; unchanged |
| graphffl | `alpha=0`, `w=1` | `tanh(z)`; kernel max Δ `0.0`, rebuilt target Δ `1.7e-15` |

Five-motif isolation is exact: only graphm3 changes, and it changes to the frozen v13 target.

## 4. Target and kernels

| item | v23 (= v13) |
|---|---|
| target sha | `d9ae32121a5c3a216bda28270c1bbbc49ea0c654538dfc9850db1929f480b861` |
| valid / edges | `7,852 / 146,894` |
| kernel min/q25/q50/q75/max/mean | `0.697489 / 0.901233 / 1.0 / 1.073… / 1.165267 / 0.981180` |
| enhanced share | `0.476058` |
| effrank / top-5 | `31.342617` / `[1.484771, 1.272241, 1.249985, 1.249966, 1.249923]` |
| Procrustes vs v7 | `0.140754` |
| Procrustes vs #579 | `0.405172` |

## 5. Verdict

The v23 port restores the frozen v13 mechanism exactly on graphm3 (the target is byte-identical),
so the next authorized Stage2/3 run measures v13's 2,344 baseline rather than v22's 2,254. It does
not surpass v7 (2,377) offline: v7 uses a different kernel family (`[0.85517, 1.12386]`,
enhanced `0.4761`), and reaching it would require a kernel change outside the #834/#839 formula
(and the #579 gap remains the forbidden double kernel). No training was started.
