# Issue #796 diagnosis — graphm3 balanced-branch dynamic range (v12 → v13)

Frozen calibration: `results/research/issue572/motif_tri_curvdiff2_coords.npz`
(sha256 `sha256:e8d152d8e01d6c11e79b326290a528780a3cb286ab0410e7717af8fdde21b345`,
content digest `8236a835b3a6731c346498ddea2e844bdef79280df36530c444e0aed9b5f4ff9`), gain `0.16092168717454267`,
all-positive curvature `[0.5917, 0.5433, 0.5109, 0.3813]`, `alpha = 0`, 146,894 motif edges.
Machine output: `DIAGNOSIS.json` / `DIAGNOSIS.log` (`diagnose.py`, rerun from clean).

## 1. What differs between v11, v12 and v13 on graphm3

All three share `z = 2.0·s_abs + 0.5·s_global + 0.2·s_local` and `g_eff = g·clip(‖c‖/‖c_ref‖,0,1)`.
They differ only in the balanced amplitude map:

| arm | balanced map | log-amplitude | kernel range |
|---|---|---|---|
| v11 | affine + hard envelope `clip(-0.2781 + 0.2700·z, -4.5139, 0.5051)` | `g_eff·m`, envelope-bound | min 0.4837, mean 0.8914 |
| v12 | `f_bal = z/(1+|z|)`, unit cap | `g_eff·f_bal ∈ (-g, +g)` | min 0.8552, mean 0.9908 |
| v13 | `f_bal = cap·u/(cap+|u|)`, `u = z/s_z`, `cap = g_wedge/g = 2.51733`, `s_z = (q75−q25)/1.349 = 1.73196` | `g_eff·f_bal`, saturated at `g·cap = 0.405094` | min 0.6975, mean 0.9812 |

## 2. Kernel distribution on graphm3 (frozen calibration, all 146,894 motif edges)

| arm | min | q25 | q50 | q75 | max | mean | std | enhanced |
|---|---|---|---|---|---|---|---|---|
| v11 | 0.4837 | 0.8395 | 0.9117 | 0.9632 | 1.0717 | 0.8914 | 0.0986 | 8.10% |
| v12 | **0.8552** | 0.9078 | 0.9854 | 1.0758 | 1.1239 | 0.9908 | **0.0834** | 47.61% |
| v13 | **0.6975** | 0.9012 | 0.9909 | 1.0670 | 1.1653 | 0.9812 | **0.0980** | 47.61% |

Reading: v12 is the flattened field the issue names — its unit cap saturates the negative tail and the
low decile never passes `0.855`, because the score's negative side is heavy (`z: min −35.04, q25 −1.51,
q50 −0.100, q75 0.831, max 2.645, std 2.282`). v13's robust standardisation restores spread inside the
bulk (`q25 = 0.9012` ≈ v12) and the wider cap extends the low tail to `0.6975` (v11 `0.4837` is the
over-damped extreme). v13's std (`0.0980`) exceeds v12 by 17.4% and matches v11's spread (`0.0986`) while
keeping the mean near one (`0.9812` vs v11 `0.8914`): a point between the two failures, not a copy of either.

## 3. Rank-32 SVD spectrum of the built targets

| target | σ1..σ5 | σ6..σ10 | effective rank |
|---|---|---|---|
| v12 m3 | 1.48470, 1.26459, 1.25000, 1.24999, 1.24999 | 1.17909, 1.15961, 1.11458, 1.07559, 1.06527 | 31.2538 |
| v13 m3 | 1.48477, 1.27224, 1.24998, 1.24997, 1.24992 | 1.19028, 1.16883, 1.12288, 1.08396, 1.07905 | 31.3426 |

The tail eigenvalues above the near-constant 1.25 block rise by 0.006–0.011 (σ2 +0.0077, σ6 +0.0112,
σ7 +0.0092, σ8 +0.0083, σ9 +0.0084, σ10 +0.0138): v13 redistributes the flat block into the informative
ranks without changing the effective rank materially.

## 4. Procrustes residuals

| pair | scale | residual (frobenius) |
|---|---|---|
| v13 m3 onto v12 m3 | 0.99004 | **0.14075** (> 0.05: a substantive mechanism change, not a rerun) |
| v13 m3 onto v7 reference | 0.99004 | 0.14075 (v12 and v7 targets share digest `a0955d49…`; consistent) |
| **v13 graphwedge onto v11 graphwedge** | 1.00000 | **2.24e-10 < 0.05** |
| graphwedge kernel field, v13 vs v11 | — | max abs diff **2.15e-13** (bit-identical within float op order) |

`alpha = 1` is the frozen v11 asymmetric map on the raw score, so the wedge branch is untouched by
construction and by measurement.

## 5. Hypothesis ledger (also in `HYPOTHESES.json`)

- **H1 (confirmed)**: the v12 balanced branch is saturated by its unit amplitude cap; the score itself is
  not degenerate (`std 2.282`). Widening the cap while preserving the bulk (robust standardisation) moves
  the tail: min 0.8552 → 0.6975, std 0.0834 → 0.0980.
- **H2 (confirmed)**: the wedge branch is bit-faithful — field `2.15e-13`, Procrustes `2.24e-10`.
- **H3 (confirmed)**: the graphm3 target is materially different from v12/v7 (Procrustes 0.14075), so the
  next Stage2 run would test a new target rather than re-running an identical one.
- **H4 (to be tested by the authorised run, not here)**: the wider low tail restores `L1→L2`
  discrimination on graphm3; the acceptance gate remains `#653` `2,301.33` hits.

## 6. Design derivation (no tuned constants)

`cap = g_wedge/g` is not free: it makes the balanced branch's saturated log-amplitude `g·cap` equal the
frozen wedge gain `0.405094`, i.e. the graphm3 all-positive branch reaches the same log-amplitude scale that
the wedge asymmetric map uses at unit amplitude. `s_z = (q75−q25)/1.349` is the Gaussian-consistent robust
scale of the score on the frozen calibration; it is the same quantile estimator the kernel already uses for
its joint scale (`q25/q50`). No lookup, no motif branch, no sign-dependent switch; the only new constant is
the frozen wedge gain already published in `issue572`.
