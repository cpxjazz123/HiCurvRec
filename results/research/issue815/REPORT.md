# Issue #815 report — `K_geo v18` on `graphrecip`

Part 1 (diagnosis + mechanism). No Stage2/3/4, no R2.

## Result

`v18` keeps the `v17` Gaussian regime weight
`alpha = clip(rho·exp(-(rho−1)^2), 0, 1)` (`7.65e-8` at `graphrecip`) and restores
`norm_weight = 0.5` as a constant on every curvature regime. The reciprocal target returns to `v9`:

| comparison (`graphrecip`) | Pearson | Spearman | RANK=32 Procrustes |
|---|---:|---:|---:|
| `v18` vs `v9` | 1.000000 | 0.999999998 | **2.15e-08** |
| `v18` vs `v16` | 0.999864 | 0.999999998 | **0.00748** |
| `v18` vs `v17` | 0.974372 | 0.964680 | 0.81933 |
| `v18` vs #729 | 0.951520 | 0.953105 | 0.82503 |

Reference motifs keep the frozen kernels: `graphwedge` Procrustes `0.04347` / Pearson `0.999993`,
`graphm3` `0.00814` / `0.999868`, `graphm4` `0.04252` / `0.993056` (all **< 0.05**).

Kernel at `graphrecip`: `[0.626079, 1.596720]`, mean `1.070624`, std `0.319202`,
enhanced share `47.79%`, effective rank `31.9535`, boosted-field deviation vs `v9` `6.05e-8`.

## Artifacts

- target `results/research/issue815/graphrecip_geokernel_v18_coords.npz`
  sha256 `76d36667222d73f79f7d782993f9f693085b7cb640547d43e2d0f13f4e50e03b`
  digest `61815175ee34bf75b2d586c4553d7f0ac5cd6b8ab033b5ff1821a69bd4bab9c8`;
- candidate `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq/` (provenance: 14 identical,
  `graphcoord.py` + `train_rqvae.py` modified, `model/*.py` 4/4 byte-identical);
- `59 passed` (`PYTEST.log`), 4-rank gloo smoke `loss=38.02877102900297` finite/nonzero
  (`DDP_SMOKE.log`), red proof against `v17` (`RED_PROOF.log`).

Part 1 acceptance is complete. Stage2/Stage3/Stage4 remain unauthorized for this issue.
