# Issue #827 report — graphm4 K_geo v20 (Part 1)

Ported the #826 v20 formula unchanged to the undirected graphm4 motif and diagnosed the
target. No training.

## Result

On graphm4 `a = 0.789458` → `w = 1` (the v9 score composition + `tanh`), bound to the
frozen #553 calibration (gain `0.116375`).

| quantity | v20 | v11 #788 | v5 #753 |
|---|---:|---:|---:|
| kernel min / max | **0.890155 / 1.110925** | 0.768711 / 1.052848 | 0.765273 / 1.060543 |
| kernel mean | **0.997690** | 0.946326 | 0.946915 |
| enhanced share | **46.02%** | 13.16% | 14.45% |
| effective rank (RANK=32) | **24.389** | 24.091 | — |
| Procrustes vs v20 | — | 0.183102 | 0.181329 |
| field Pearson / Spearman vs v11 | 0.8169 / 0.8009 | — | — |

`#553 curvdiff` target: Procrustes `0.341234`. Top singular values are essentially
preserved (v20 `1.49400, 0.92370, 0.73358…` vs v11 `1.49403, 0.92917, 0.74074…`).

## Health verdict

**Healthy but distinct.** Valid 9,754 nodes, finite positive kernel, non-collapsed
rank-32 spectrum (effective rank 24.389 vs 24.091), zero-diagonal symmetric adjacency,
bitwise zero-curvature branch. v20 is not a v11 drop-in (`Procrustes 0.183`); the v9
score + `tanh` re-centres the kernel at 1 and narrows the damping. Whether this geometry
improves recall requires an authorized Stage3, compared against v5 2,368 / v11 2,340 /
#553 2,313.

## Artifacts

- candidate `stage2_RQ-VAE/TIGER_2018_graphm4_geokernel_v20_rq/` (14 sourced files,
  `graphcoord.py` + `train_rqvae.py` modified, `curvdiff_m4.py` + `zero_diag.py` +
  `geokernel_v20_m4.py` + tests added; model 4/4 byte-identical);
- target sha `7fbf2a332130d6e71c91970933e5879c8a66426acf3ba9eb2d296fb55d638537`,
  valid 9,754, 786,506 motif edges;
- `57 passed` (`PYTEST.log`); 4-rank gloo smoke loss `34.11130952963604` (`DDP_SMOKE.log`);
- `results/research/issue827/` (`DIAGNOSIS.md/json`, `PROVENANCE.json`, `VERDICT.md`,
  `MODULE_CHECKS.json`).
