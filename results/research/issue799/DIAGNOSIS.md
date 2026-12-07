# Issue #799 diagnosis — v13 unified kernel on graphrecip

Frozen calibration: `results/research/issue729/motif_recip_mixed_coords.npz`
(sha256 `901f4a83b759075e5d3d4e03dfd20d2b7292e23cadc6d69f859eec600d970c2e`,
content digest `5e4c454164fdf9f9dd49d4cc3af51a366f9f5356c88b37b72370d2bed2aa674f`),
`c = [-0.9943333268, -0.9941499233, 0.4974428117, 0.1854707003]`, `g = 0.46827845433839166`,
block scales `[0.8405, 0.6871, 0.9935, 0.9917]`; motif = `GR.reciprocal_adjacency(forward)`,
7,156 reciprocal edges, 2,052 items with reciprocal degree > 0.
Machine output: `DIAGNOSIS.json`, `DIAGNOSIS.log`.

## 1. Regime weight

`negative_mass = 0.744361`, `A_ref = 0.1418421284` ⇒ `alpha = clip(5.248, 0, 1) = 1.0`.
The graphrecip calibration sits beyond the asymmetry reference, so the migrated kernel runs the
frozen v11 asymmetric branch; the widened balanced branch is present in code and is exercised by
the all-positive unit tests, but is inactive at this calibration.

## 2. Score and kernel distribution (7,156 reciprocal edges)

`z` (the same three-term score with `D_full`): min `-14.5163`, q25 `-2.7945`, q50 `-0.9645`,
q75 `-0.0997`, max `2.6623`, std `3.3433` — a heavy negative tail.

| arm | min | q25 | q50 | q75 | max | mean | std | enhanced |
|---|---|---|---|---|---|---|---|---|
| v9 (tanh) | 0.6261 | 0.7991 | 0.9771 | 1.3837 | 1.5967 | 1.0706 | 0.3192 | 47.79% |
| **v13** | **0.1401** | **0.6166** | **0.7771** | **0.8669** | **1.2291** | **0.7194** | **0.2099** | **1.93%** |

`balanced_cap = WEDGE_GAIN_REF / g = 0.86507`, `robust_scale = 1.997653` (recorded; inactive at
`alpha = 1`). Field max abs difference vs v9 `1.4509`; Procrustes of the built v13 target onto the
v9 target `0.8213` on 2,052 shared valid items — a new target, not a refit.

**Interpretation.** The v11 affine envelope `clip(-0.2781 + 0.2700 z, -4.5139, 0.5051)` is
damping-dominated on this calibration because the reciprocal score's negative mass is large: 98.07%
of edges are damped, mean kernel `0.7194` (`v9`: 1.0706, 47.79% enhanced). The issue prescribes this
formula unchanged; the observation is recorded as a risk for the run segment — the later Stage3
result decides whether the heavy damping helps or hurts the reciprocal dyad.

## 3. Rank-32 spectrum of the v13 target

Top singular values `1.39866, 1.28268, 1.27616, 1.27111, 1.25868, 1.25265, 1.24950, 1.23628,
1.23357, 1.22980`; effective rank `31.9403`. The tail above the `1.25` block is populated, so the
weighted motif keeps a full-rank coordinate system.

## 4. Hard invariants

- `sum|c| == 0` or `g == 0` → `K ≡ 1` and `build_target` takes `GR.build_arrays` bit-identically
  (unit test `test_zero_curvature_end_to_end_matches_graphrecip_bitwise`).
- `c → 0` from either sign and `g → 0+` converge to `K = 1` (`test_kernel_is_continuous_*`).
- `K > 0` finite, bounded by the v11 envelope; explicit `setdiag(0)` and `(out - out.T).nnz == 0`;
  weights follow the stored, non-canonical CSR order (`test_weighted_adjacency_keeps_the_stored_entry_order`).
- `alpha(c)` is continuous (piecewise-linear kinks at coordinate zero crossings only) and monotone on
  the all-positive → mixed interpolation.
