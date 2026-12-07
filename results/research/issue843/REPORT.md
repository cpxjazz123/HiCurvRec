# Issue #843 REPORT — graphrecip K_geo v23

## 1. Migration

- Copied `graphcoord/TIGER_2018_graphrecip_rq` → `TIGER_2018_graphrecip_geokernel_v23_rq/`;
  `model/*.py` 4/4 byte-identical.
- Added `geokernel_v23_recip.py` (v23 formula verbatim: alpha-gated centering + signed/unsigned
  blend), `curvdiff_mixed.py`, `zero_diag.py`, stable SVD, trainer binding
  (`RecipTarget`, `GR.FORWARD_SHA256`/`ITEMS_SHA256`/`METADATA_SHA256`).

## 2. Regime and target

| quantity | value |
|---|---|
| curvatures | `-0.99433 / -0.99415 / 0.49744 / 0.18547` |
| alpha / w / gate | `7.6490523e-8 / 1.0 / 0.9999999854` |
| gain | `0.468278` |
| target sha | `e662d6d174a637cca3f18421db79c760fbf0fdedd56b32c33b7100abc4da3fca` |
| valid / edges | `2,052 / 7,156` |
| kernel min/q25/q50/q75/max/mean | `0.626079 / … / 1.596720 / 1.070624` |
| enhanced share | `0.477921` |

## 3. Comparison

| reference | Procrustes | effective rank |
|---|---|---|
| v18 #815 | **1.926e-8** | 31.9534855122 (v23: 31.9534855124) |
| #729 Stage-1 | 0.825032 | 31.955446 |

## 4. Verification

`48 passed`; 4-rank gloo DDP PASS (finite/nonzero); red mutation (forced balanced branch)
captured; zero curvature `K≡1` and end-to-end bitwise equality tested; `model/*.py` zero diff;
no Stage2/SID/Stage3/Stage4 started.
