# Issue #1109 four-block alignment diagnostic

## Inputs

- Frozen Phase 1 recip k64 checkpoint:
  `results/stage2_RQ-VAE/_runs/stage2_e470cad7baa2487290563e27dc69d40d/TIGER_2018_graphrecip_k64_base_rq/result/rqvae_best.pth`
- Step 0 target:
  `results/research/issue1109/calibration/motif_recip_mixed_coords.npz`
- Diagnostic: encode the 9,922 items with the frozen checkpoint, capture the
  residual entering L3, compare its four 8-d blocks against the Step 0 target
  blocks on the 2,052 valid nodes.  No training was performed.

## Block means

| block | residual mean norm | target mean norm | residual eff. rank | target eff. rank |
|---|---:|---:|---:|---:|
| 1 | 0.0456 | 2.006 | 5.55 | 5.33 |
| 2 | 0.0451 | 1.710 | 6.38 | 7.57 |
| 3 | 0.0462 | 1.273 | 5.58 | 7.98 |
| 4 | 0.0462 | 1.156 | 5.29 | 8.00 |

## Block-norm correlation (rows residual, cols target)

```
[[ 0.1605, -0.1018,  0.1740,  0.1184],
 [ 0.1577, -0.0783,  0.1780,  0.1007],
 [ 0.1715, -0.0847,  0.1895,  0.1124],
 [ 0.1528, -0.1161,  0.1770,  0.1005]]
```

Every residual block has its largest absolute correlation with **target block
3**, not its diagonal block.  The diagonal correlation for block 2 is negative.
Mean principal angles between corresponding top-4 subspaces are 46.09, 42.14,
45.89 and 43.33 degrees; these are not aligned subspaces.

## Gate

`aligned = false`:
- diagonal is not the row maximum;
- diagonal is not the column maximum;
- block 2 diagonal correlation is negative.

Per the issue rule, the mixed-curvature selection direction is stopped.  The
Step 0/L3-only implementation remains as historical evidence; it must not be
used for Stage2/Stage3.
