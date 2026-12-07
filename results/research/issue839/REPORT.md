# Issue #839 REPORT — graphm3 K_geo v23

## 1. Diagnosis

| metric | v13 #797 | v22 #838 | Δ |
|---|---:|---:|---:|
| Stage2 L2 collision | 0.437714 | 0.438218 | +0.0005 |
| L1 first-loss | 12,305 | 12,092 | −213 |
| L2 first-loss | 8,279 | 8,270 | −9 |
| L3 first-loss | 979 | 1,177 | **+198** |
| full-SID first-loss | 865 | 979 | **+114** |
| hits | 2,344 | 2,254 | −90 |

L2 is not the regression; L3/full are. The only v13↔v22 formula difference on m3 is the
balanced-branch centering (`u=z/scale` vs `u=(z−q50)/scale`), i.e. the 0.008136 Procrustes target
rotation.

## 2. v23 formula

```
z_bal = z − alpha * q50(z),   alpha = clip(negative_mass/0.1418421284, 0, 1)
```

Pure manifold gate, no motif branch/lookup/`K_- * K_+`; zero curvature `K≡1`.

## 3. Offline evidence

| motif | v23 vs frozen target |
|---|---|
| graphm3 | **bitwise v13** (sha `d9ae3212…`, Procrustes `2.2e-15`) |
| graphwedge | alpha=1 → v22 branch unchanged (`59a717cc…`) |
| graphm4 | w=1 → tanh, centering irrelevant |
| graphrecip | w=1, gate=1 → tanh, unchanged |
| graphffl | w=1 → tanh; kernel max Δ **0.0**, rebuilt target Δ `1.7e-15` |

v23 m3: target sha `d9ae3212…`, valid 7,852, edges 146,894; kernel `[0.697489, 1.165267]`,
mean `0.981180`, enhanced `0.476058`; effrank `31.342617`; Procrustes vs v7 `0.140754`, vs #579
`0.405172`.

## 4. Verification

`56 passed`; 4-rank gloo DDP PASS (finite/nonzero); red mutation (forced wedge regime) captured;
zero curvature and end-to-end bitwise equality tested; `model/*.py` byte-identical; no
Stage2/SID/Stage3/Stage4 started.
