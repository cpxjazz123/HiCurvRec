# Issue #846 REPORT — graphffl K_geo v23 (directed)

## 1. Migration

- Copied `graphcoord/TIGER_2018_graphffl_rq` → `TIGER_2018_graphffl_geokernel_v23_rq/`;
  `model/*.py` 4/4 byte-identical.
- Added `geokernel_v23_ffl.py` (v20 directed kernel + `z_bal = z − alpha·q50(z)`),
  `curvdiff_ffl.py`, stable SVD, trainer binding (`FFLTarget`, `GF` hashes).

## 2. Regime and target

| quantity | value |
|---|---|
| curvatures | `0.60001 / 0.37524 / 0.60175 / 0.29419` |
| alpha / w / gate | `0.0 / 1.0 / 0.0` |
| gain | `0.198030` |
| target sha | `e2db5b2807cecc35ee3d6fe13445e976d5880666317a04d268e1c661768e4cbd` |
| valid / FFL edges | `6,883 / 71,310` |
| kernel min/q50/max/mean | `0.820345 / … / 1.195005 / 0.965694` |
| enhanced share | `0.410630` |

## 3. Comparison

| reference | Procrustes | effective rank |
|---|---|---|
| v20 #826 | **2.356e-15** | 4.240253 |
| v9 #774 | **2.356e-15** | 4.240253 |
| v18 #822 | 0.058336 | 4.216028 |

## 4. Verification

`57 passed`; 4-rank gloo DDP PASS (finite/nonzero); red mutation (forced `alpha=1`) captured;
zero curvature `K≡1` and end-to-end bitwise equality tested; directed adjacency keeps its
asymmetry and drops self-loops; `model/*.py` zero diff; no training started.
