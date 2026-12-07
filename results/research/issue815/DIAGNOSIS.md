# Issue #815 — `K_geo v18` on `graphrecip`: Gaussian regime weight + constant `0.5·s_global`

Arm: `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq` (Part 1 only; no training).
Numerical source: `DIAGNOSIS.json` / `DIAGNOSIS.log` (`diagnose.py`, exit 0), target built by
`build_target.py` (`BUILD_TARGET.log`), provenance in `PROVENANCE.json`.
Calibration: `results/research/issue729/motif_recip_mixed_coords.npz`
sha256 `901f4a83b759075e5d3d4e03dfd20d2b7292e23cadc6d69f859eec600d970c2e`,
content digest `5e4c454164fdf9f9dd49d4cc3af51a366f9f5356c88b37b72370d2bed2aa674f`;
curvatures `[-0.9943333268165588, -0.994149923324585, 0.4974428117275238, 0.18547070026397705]`;
zero-curvature gain `g = 0.46827845433839166`; `RANK = 32`.

## Decision

`choice = RESTORE_CONSTANT_NORM`. `v17` (issue #812) proved that removing `0.5·s_global`
collapses the `graphrecip` enrichment from `2.3989` bits to `0.9941` bits and stage3
`hits@10` from `2,234` to `2,120`. `v18` therefore keeps the `v17` Gaussian regime weight

- `alpha = clip(rho · exp(-(rho-1)^2), 0, 1)`, `rho = negative_mass / 0.14184212840073654`

and restores `norm_weight = 0.5` as a **constant** on every curvature regime. The three
reference motifs (`rho ≤ 1`) are unchanged because `gate = 0` there; at `graphrecip`
(`rho = 5.2478`, `alpha = 7.64905230436034e-08`) the score is again the `v9` field
`0.5·s_global + s_local` up to the documented `7.6e-8` envelope residual.

## Four-motif fidelity (kernel distribution, Pearson/Spearman, RANK=32 Procrustes)

`Procrustes = ‖Q_v18 − Q_ref‖_F` after orthogonal alignment of the rank-32 coordinate matrices,
computed on the shared valid items.

### `graphwedge` (1/5) — vs `v11` (#786), limit `alpha = 1`, `gate = 0`

| quantity | `v18` | `v11` |
|---|---:|---:|
| kernel min / q25 / q50 / q75 / max | 0.160643 / 0.464055 / 0.746563 / 0.892474 / 1.160646 | 0.160643 / 0.460301 / 0.746583 / 0.895133 / 1.167423 |
| mean / std | 0.671418 / 0.266990 | 0.671242 / 0.270083 |
| enhanced share | 0.050111 | 0.056473 |

`Pearson = 0.9999932870667878`, `Spearman = 0.999997276647003`,
**`Procrustes = 0.043467758411280304 < 0.05`** (shared 9,913). PASS.

### `graphm3` (3/5) — vs `v13` (#797), limit `alpha = 0`, `gate = 0`

| quantity | `v18` | `v13` |
|---|---:|---:|
| kernel min / q25 / q50 / q75 / max | 0.697569 / 0.905969 / 1.000000 / 1.073882 / 1.169425 | 0.697489 / 0.901233 / 0.990926 / 1.066973 / 1.165267 |
| mean / std | 0.987123 / 0.099342 | 0.981180 / 0.097993 |
| enhanced share | 0.499993 | 0.476058 |

`Pearson = 0.9998678599825704`, `Spearman = 0.9999999999880234`,
**`Procrustes = 0.008135955408203915 < 0.05`** (shared 7,852). PASS.

### `graphm4` (2/5) — vs `v11` (#788), limit `alpha = 0`, `gate = 0`

| quantity | `v18` | `v11` |
|---|---:|---:|
| kernel min / q25 / q50 / q75 / max | 0.791377 / 0.947274 / 1.000000 / 1.079610 / 1.191573 | 0.768711 / 0.916362 / 0.938003 / 0.972294 / 1.052848 |
| mean / std | 1.014851 / 0.081194 | 0.946326 / 0.039928 |
| enhanced share | 0.499999 | 0.131557 |

`Pearson = 0.993055629546031`, `Spearman = 0.9987230911962135`,
**`Procrustes = 0.04251697574122393 < 0.05`** (shared 9,754). PASS.

### `graphrecip` (4/5) — vs `v17` / `v16` / `v9` / #729

`alpha = 7.64905230436034e-08`, `gate = 0.9999999854243031`,
`abs_weight = 2.9151393743376275e-08`, `norm_weight = 0.5`, `local_weight = 0.9999999883394426`.

| quantity | `v18` | `v17` | `v16` | `v9` |
|---|---:|---:|---:|---:|
| kernel min | 0.626079 | 0.626378 | 0.594041 | 0.626079 |
| kernel q25 | 0.799052 | 0.826473 | 0.800740 | 0.799052 |
| kernel q50 | 0.977054 | 0.992519 | 0.968785 | 0.977054 |
| kernel q75 | 1.383711 | 1.433713 | 1.348159 | 1.383711 |
| kernel max | 1.596720 | 1.597217 | 1.569238 | 1.596720 |
| mean | 1.070624 | 1.106895 | 1.056992 | 1.070624 |
| std | 0.319202 | 0.320040 | 0.304108 | 0.319202 |
| enhanced share | 0.477921 | 0.494410 | 0.464226 | 0.477921 |

| pairwise | Pearson | Spearman | Procrustes |
|---|---:|---:|---:|
| `v18` vs `v17` | 0.974372 | 0.964680 | 0.8193297565253500 |
| `v18` vs `v16` | 0.999864 | 0.9999999979533184 | **0.007480116213598427** |
| `v18` vs `v9` | 0.9999999999999998 | 0.9999999981252397 | **2.1504666886754616e-08** |
| `v18` vs #729 | 0.951520 | 0.953105 | 0.8250321822038349 |

`max |K_v18 − K_v9| = 6.050244527600057e-08` on 2,052 shared valid items; spectrum top-10
`1.383743…1.233050`, effective rank `31.953485512938496`.

Requirements: `v18` vs `v9` `Procrustes < 0.01` and `Pearson > 0.9999` → **PASS**
(`2.15e-08`, `1.0000`); `v18` vs `v16` `Procrustes < 0.01` → PASS (`0.00748`);
`v18` vs `v17` materially different (`0.8193`) and vs #729 (`0.8250`), i.e. the restore is a
real target transition, not a relabel.

## Hard constraints

1. **Pure manifold curvature, no motif branch / no lookup / no new fitted constant**:
   `geokernel_v18_recip.py` keeps only the frozen calibration constants
   (`A_ref = 0.14184212840073654`, `WEDGE_GAIN_REF = 0.40509366091111926`, `ABS_WEIGHT = 2.0`,
   `LOCAL_WEIGHT = 0.2`, `NORM_WEIGHT = 0.5`, the frozen affine envelope). Gate, weights and
   amplitude are the issue-mandated formulas; no `.npz` amplitude table, no `np.interp`, no
   `K_-·K_+`, no `+1` head. `test_no_motif_branch_and_no_lookup` enforces the source scan.
2. **Zero-curvature strict degeneration and continuity**: `K ≡ 1` for `‖c‖ = 0` or `g = 0`
   (`test_zero_curvature_and_gain_are_exactly_one`), `build_target` takes `GR.build_arrays`
   and matches bitwise on `raw/coords/mu/sd/valid/item_ids`
   (`test_zero_curvature_end_to_end_matches_graphrecip_bitwise`); `c → 0` and `g → 0+`
   converge to 1 (`test_kernel_is_continuous_at_zero_curvature_for_both_signs`,
   `test_kernel_is_continuous_as_gain_goes_to_zero`).
3. **Structural invariants**: `K > 0` finite and bounded; `weighted_adjacency` keeps the
   stored CSR entry order (`test_weighted_adjacency_keeps_the_stored_entry_order`), removes
   self-loops, explicitly symmetrises with `(out − out.T).nnz == 0` and rejects non-positive
   data (`test_weighted_adjacency_removes_self_loops_and_stays_symmetric`); reciprocity
   control on same-degree topologies (`test_same_degree_topologies_produce_different_reciprocal_motifs`).

## Test evidence

`PYTEST.log`: `59 passed` on `stage2_RQ-VAE/TIGER_2018_graphrecip_geokernel_v18_rq/tests`
(exit 0). `DDP_SMOKE.log`: real `world_size=4` gloo run, loss `38.02877102900297`, gradient
finite and nonzero (exit 0). `RED_PROOF.log`: `v17` has `norm_weight_effective = 7.287848435844069e-09`,
so the v18 constant-`0.5` spec is red on the parent implementation (exit 0).

Two assertions authored in the first pass demanded exact `v9` agreement (`atol = 1e-12` and
`Spearman |Δ| ≤ 1e-9`). That contradicts the frozen mechanism itself: `alpha = 7.65e-8` leaves
`abs_weight = 2.9e-8` and `local_weight = 1 − 1.2e-8`, so the deviation is bounded by
`alpha · max|m| = 3.45e-7`, measured `max|z − z_v9| = 4.83e-8` and
`max|K − exp(g·tanh z)| = 2.27e-8`; the field Spearman deviation is `1.87e-9` from rank
swaps of values that differ by ~1e-8. The assertions were corrected to the derived bounds
(`1e-6` / `1e-7`) with the justification inline; the mechanism was not touched.

## Conclusion

The `v18` kernel restores the `v9`/`v16` target on `graphrecip` (`Procrustes 2.15e-8`) while
removing the `v16` 7.5% asymmetric blend, and preserves all three reference motifs
(`Procrustes 0.0081–0.0435`, all `< 0.05`). Zero-curvature, continuity and structural
invariants hold. **Part 1 acceptance is satisfied; training is not authorized by this issue.**
