# Issue #820 — `K_geo v18` on the directed `graphffl` motif (5/5)

Arm: `stage2_RQ-VAE/TIGER_2018_graphffl_geokernel_v18_rq` (Part 1 only; no training).
Numerical source: `DIAGNOSIS.json` / `DIAGNOSIS.log` (exit 0), target built by
`build_target.py` (`BUILD_TARGET.log`, exit 0), provenance in `PROVENANCE.json`.
Calibration: `results/research/issue600/motif_ffl_curvdiff_coords.npz`
sha256 `ca2eca4b7bb30e6fe732bec9b7560235a65c1d7c4c3c418e03444538ba44d494`,
curvatures `[0.6000089049339294, 0.37523549795150757, 0.6017548441886902, 0.2941867411136627]`
(all positive), block scales `[0.97407407, 0.97885627, 0.98636925, 0.97123951]`,
gain `0.19803038547465807`; `RANK = 32`, `directed = true`, `valid = 6,883`.

## Regime on the frozen directed FFL manifold

`negative_mass = 0` → `rho = 0` → `alpha = 0`, `gate = 0`,
`abs/norm/local = 2.0 / 0.5 / 0.2`, `cap = WEDGE_GAIN_REF/g = 2.0456136564101124`.
So the unified v18 formula takes its all-positive balanced branch
`K = exp(g·f_bal(z − q50))`, with
`z = 2.0·s_abs + 0.5·s_global + 0.2·s_local_signed`.
No motif branch, no `.npz` lookup, no refit.

## Directed construction and invariants

- `w = ffl_adjacency(forward)`: 71,310 directed FFL edges from 136,034 binary forward edges;
  `(w − wᵀ).nnz = 134,936` asymmetric directed entries.
- Reweighted in the stored CSR order (`out.indptr`/`indices` unchanged, `out.data = w.data·K`),
  no `sort_indices`, self-loops removed, **no symmetrisation**.
- Row-degree normalisation `S = D^{-1/2} w`, `G = S + 0.5 S²`, rank-32 stable SVD,
  standardised on `degree > 0`.
- Target: 6,883 valid nodes, 13,952 masked; reweighted asymmetric edges 135,128.
- `K ∈ [0.687285, 1.178928]`, positive and finite; `q50 = 1.000000`, mean `0.986989`.

## `v18` vs `#773/#774` (`v9 tanh`, 2,437 hits) on the same directed edges

The inline v9 reference reproduces the #773 identity kernel statistics **bit-for-bit**
(`max_abs_drift = 0.0`), so the comparison path is validated.

| quantity | `v18` (this issue) | `v9 #773` |
|---|---:|---:|
| kernel min | 0.687285 | 0.820345 |
| q25 | 0.891799 | 0.842545 |
| q50 | 1.000000 | 0.949840 |
| q75 | 1.088668 | 1.080427 |
| max | 1.178928 | 1.195005 |
| mean | 0.986989 | 0.965694 |
| std | 0.112093 | 0.120229 |
| enhanced share | 50.00% | 41.06% |
| damped share | 50.00% | 58.94% |

| comparison | value |
|---|---:|
| field Pearson | 0.9649520058 |
| field Spearman | 0.9973155848 |
| max field abs difference | 0.1330604045 |
| RANK=32 Procrustes v18 vs v9 | **0.0583360253** (scale 0.9982970) |
| RANK=32 Procrustes v18 vs Euclidean #498 | 0.9974607185 (scale 0.0677043) |
| shared valid rows | 6,883 |

Reading: the cap-scaled balanced map re-centres the kernel on 1 (q50 `1.0000`) and widens the
lower tail (`min 0.6873` vs `0.8203`), while preserving the edge ordering almost perfectly
(Spearman `0.9973`). The target is close to but materially distinct from the v9 `tanh`
target (Procrustes `0.0583`), and far from the frozen Euclidean FFL target (`0.9975`).

## Five-motif unified consistency (same v18 function over five frozen calibrations)

| motif | curvatures regime | rho | alpha | gate | branch | formula reduction |
|---|---|---:|---:|---:|---|---|
| `graphwedge` v11 #786 | mixed, rho = 1 | 1.000000 | 1.0 | 0 | `asymmetric_envelope` | v11 affine envelope on the raw score |
| `graphm4` v11 #788 | all positive | 0 | 0 | 0 | `balanced_all_positive` | v13 `f_bal(z−q50)`, `cap = g_wedge/g` |
| `graphm3` v13 #797 | all positive | 0 | 0 | 0 | `balanced_all_positive` | v13 `f_bal(z−q50)` |
| `graphrecip` v18 #818 | mixed, rho = 5.2478 | 5.247812 | 7.65e-8 | 1.0 | `signed_tanh` | v9 `tanh(0.5 s_global + s_local_signed)` |
| **`graphffl` v18 #820** | **all positive** | **0** | **0** | **0** | **`balanced_all_positive`** | **v13 `f_bal(z−q50)`** |

All five share the same constants (`A_ref = 0.14184212840073654`,
`WEDGE_GAIN_REF = 0.40509366091111926`, `ABS = 2.0`, `NORM = 0.5`, `LOCAL = 0.2`),
the same Gaussian `alpha`, the same parameter-free gate and the same constant `0.5·s_global`.
The directed FFL evaluation lands on the all-positive branch exactly as `graphm3`/`graphm4`,
and the reciprocal calibration still lands on the `tanh` branch — one function, five regimes.

## Hard constraints

1. **Zero curvature / zero gain**: `K ≡ 1` exactly
   (`test_zero_curvature_and_gain_are_exactly_one`) and `build_target` takes
   `GF.build_arrays` bitwise on `raw/coords/mu/sd/valid/item_ids`
   (`test_zero_curvature_end_to_end_matches_graphffl_bitwise`).
2. **Continuity and generality**: `c → 0` (both signs) and `g → 0+` converge to 1
   (`test_kernel_is_continuous_*`); the mixed-sign reciprocal and the all-positive FFL
   calibrations both produce finite kernels; no motif branch, no lookup, no `K_-·K_+`,
   no `+1` head (`test_no_motif_branch_and_no_lookup`).
3. **Directed invariants**: `K > 0` finite, self-loops removed, stored CSR order preserved
   (`test_directed_adjacency_keeps_the_stored_entry_order`), asymmetry retained
   (`asym == (out−outᵀ).nnz > 0`), same-degree topology control
   (`test_same_degree_topologies_produce_different_ffl_motifs`), curvature gradcheck nonzero.

## Test evidence

`PYTEST.log`: **60 passed** (exit 0). One assertion was authored with `atol = 1e-12` for the
documented all-positive score sum; the production guards (`1e-12` joint scale/distance,
`1e-30` block-weight sum) make the identity exact only to `3.04e-12` (measured), so it was
corrected to `atol = 1e-10` with the derivation inline — the mechanism was not touched.
`DDP_SMOKE.log`: real `world_size=4` gloo run, loss `30.431882567997853`, gradient finite and
nonzero. `RED_PROOF.log`: the #773 v9 kernel has no `asymmetry`/`signed_local_gate`/
`balanced_cap` (red on the v18 spec).

## Conclusion

The zero-hand-tuned v18 formula migrates to the directed FFL motif with the same analytic
constants; on the frozen all-positive FFL calibration it is the v13 balanced branch. The
target is built, hash-bound and valid on 6,883 nodes with asymmetry preserved. Part 1
acceptance is satisfied; training is not authorized by this issue.
