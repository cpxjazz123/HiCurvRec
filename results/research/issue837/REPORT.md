# Issue #837 REPORT — graphm3 K_geo v22

## 1. Migration

- Copied `graphcoord/TIGER_2018_graphm3_rq` → `TIGER_2018_graphm3_geokernel_v22_rq/`;
  `model/*.py` 4/4 byte-identical.
- Added `geokernel_v22_m3.py` (v22 formula verbatim, m3 calibration
  `issue572/motif_tri_curvdiff2_coords.npz`, triangle closure `(A^2)⊙A`), `curvdiff_m3.py`,
  `zero_diag.py`, stable SVD, trainer binding (GraphTarget, `GC.ITEMS_SHA256`/`METADATA`).

## 2. Regime and target

| quantity | value |
|---|---|
| curvatures | `0.59175 / 0.54326 / 0.51091 / 0.38134` |
| asymmetry `alpha` / transition `w` / gate | `0.0 / 0.0 / 0.0` |
| anisotropy | `0.15380` |
| gain | `0.160922` |
| target sha | `228f3bf42e7545cc369fade0d171a86912931bda69b2100c95d282dfe75c9cdc` |
| valid / edges | `7,852 / 146,894` |
| kernel min/q25/q50/q75/max/mean | `0.697569 / 0.905969 / 1.0 / 1.073882 / 1.169425 / 0.987123` |
| enhanced / damped share | `0.499993 / 0.499993` |

## 3. Comparison

| reference | Procrustes | effective rank | kernel min/mean/max |
|---|---|---|---|
| v13 #796 | **0.008136** | 31.343 | 0.69749 / 0.98118 / 1.16527 |
| v7 #761 | 0.148058 | 31.254 | 0.85517 / 0.99081 / 1.12386 |
| #579 | 0.406003 | 31.173 | 1.00006 / 1.05006 / 1.09407 |

v22 spectrum: effrank `31.345`; top-5 `[1.484776, 1.272518, 1.249986, 1.249968, 1.249928]`
(v13: `[1.484771, 1.272241, 1.249985, 1.249966, 1.249923]`).

## 4. Verification

`56 passed`; 4-rank gloo DDP PASS; red mutation captured; zero curvature `K≡1` and end-to-end
bitwise equality tested; no Stage2/SID/Stage3/Stage4 started.
