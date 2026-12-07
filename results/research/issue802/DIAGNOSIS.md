# Issue #802 diagnosis — K_geo v14: heavy-negative-mass fix and the four-motif unified kernel

Frozen calibrations: graphwedge `issue572` (`c = [-0.3187, 0.6222, 0.6609, 0.6451]`, gain 0.405094),
graphm3 `issue572` (`c = [0.5917, 0.5433, 0.5109, 0.3813]`, gain 0.160922), graphm4 `issue553`
(gain 0.116375), graphrecip `issue729` (`c = [-0.9943, -0.9941, 0.4974, 0.1855]`, gain 0.468278,
sha256 `901f4a83…`). One kernel function (`v14_kernel` in `diagnose.py`, no motif argument) is
evaluated with each motif's own calibration, `c_ref` and adjacency (`GW.motif_matrix`,
`GM3.triangle_adjacency`, `GM4.square_motif_adjacency`, `GR.reciprocal_adjacency`).
Machine output: `DIAGNOSIS.json`, `DIAGNOSIS.log`.

## 1. The v14 change

```
rho    = negative_mass / A_ref                              A_ref = 0.1418421284 (wedge calibration)
alpha  = rho * exp(1 - rho)                                 0 at rho=0, 1 at rho=1, 0.075 at rho=5.248
z      = 2.0 s_abs + 0.5 s_global + 0.2 s_local             unchanged v13 score with D_full
u_bal  = (z - q50(z)) / ((q75-q25)/1.349)                   balanced branch on the median-centred score
f_bal  = cap u_bal / (cap + |u_bal|)                        cap = WEDGE_GAIN_REF / g
m_asym = clip(-0.2781295757 + 0.2699537999 z, -4.5139, 0.5051)   raw score, unchanged v11 map
m      = (1-alpha) f_bal + alpha m_asym
K      = exp(g_eff m)                                       g_eff = g clip(‖c‖/‖c_ref‖, 0, 1)
```

No new fitted scalar: `rho` uses the published `A_ref`, the decay uses no temperature, and the only
distributional statistic is the median already available as a quantile. `alpha` is continuous
(`rho·e^{1−rho}`), 0 at `c → 0`, and never saturates the wedge-calibrated envelope onto a curvature
regime far beyond its calibration.

## 2. Four motifs, one formula

| motif | rho | alpha | kernel min/q25/q50/q75/max | mean | std | enhanced | reference | Procrustes |
|---|---|---|---|---|---|---|---|---|
| graphwedge | 1.000 | **1.000** | 0.1606/0.4603/0.7466/0.8951/1.1674 | 0.6712 | 0.2701 | 5.65% | v11 target | **2.24e-10** |
| graphm3 | 0.000 | **0.000** | 0.6976/0.9060/1.0000/1.0739/1.1694 | 0.9871 | 0.0993 | 50.0% | v13 target | **0.00814** |
| graphm4 | 0.000 | **0.000** | 0.7914/0.9473/1.0000/1.0796/1.1916 | 1.0149 | 0.0812 | 50.0% | v11 target | **0.04252** |
| graphrecip | 5.248 | **0.07502** | 0.6391/0.8033/0.9875/1.1278/1.3081 | 0.9652 | 0.1771 | **49.02%** | v13 target | 0.05238 |

- **graphwedge**: `alpha = 1` and the affine envelope is not clipped on this calibration, so the field
  is bit-identical to v11 (Procrustes `2.24e-10`, kernel stats equal).
- **graphm3**: `alpha = 0`; only the balanced branch's median centring differs from v13 (Procrustes
  `0.00814 < 0.05`; kernel median `0.9909 → 1.0000`).
- **graphm4**: `alpha = 0`; the same formula moves the m4 field toward the centred balanced map
  (v11 enhanced `13.16%` → v14 `50.0%`) while staying within `0.04252 < 0.05`.
- **graphrecip**: `alpha` drops from the saturating `1.0` to `0.07502`, so the field is 92.5% centred
  balanced branch: enhanced share `1.93% → 49.02%`, median `0.7771 → 0.9875`, mean `0.7194 → 0.9652`,
  `median |log K|` `0.2522 → 0.1497` (41% less concentrated), and the target moves materially from v13
  (Procrustes `0.05238 > 0.05`).

## 3. Spectra

Reciprocal v14 target (diffusion matrix of the **weighted** adjacency): top-10 singular values
`1.39786, 1.28903, 1.27579, 1.26603, 1.25826, 1.25233, 1.24889, 1.23976, 1.23564, 1.22980`;
effective rank `31.9402` (v13 `31.9403`). The diffusion spectrum stays full-rank; the change is in the
relative edge weighting, not a degenerate collapse.

## 4. Hard invariants

- `sum|c| == 0` or `g == 0` → `K ≡ 1` and `build_target` takes `GR.build_arrays` bit-identically
  (`test_zero_curvature_end_to_end_matches_graphrecip_bitwise`).
- `c → 0` from both signs and `g → 0+` converge to `K = 1`; `alpha` is continuous under grid
  refinement (`max step` halves; test asserts the refinement inequality).
- `K > 0` finite, `setdiag(0)`, `(out - out.T).nnz == 0`, weights follow the stored, non-canonical
  CSR order.
- The source has no motif branch (`motif ==`), no `.npz` lookup, no `K_- * K_+`, no `+1` head.
