# Issue #777 verdict — graphwedge K_geo v9 implementation (no training)

**INFRA_MODE = FROZEN.** Implementation-only issue; no Stage2/SID/Stage3/Stage4 was run.
No public Infra file was modified (`tools/`, `assets/`, Stage3 trainer, `CLAUDE.md`, skill).

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | directory, baseline SHA, copy manifest + per-file SHA, mechanism diff, frozen inputs, `model/*.py` zero diff, canonical `target_identity.json` with actual `c/Σ|c|` weights | tree copied from `graphcoord/TIGER_2018_graphwedge_rq`; model byte-identical; added `geokernel_v9_wedge.py`, `curvdiff_mixed.py`, `zero_diag.py`, removed none; changed `graphcoord.py`, `train_rqvae.py`; sidecar has `path`/`sha256`/`content_digest`/`rule_id` and signed weights `[-0.1418421, 0.2769146, 0.2941512, 0.2870920]` | `PROVENANCE.json`:sha256 `eaf5ecad…`; tree `target_identity.json`:sha256 `c5a41526…`; model diff `[]` | PASS |
| C2a | zero curvature (`Σ|c|=0` or `g=0`) returns `K≡1` and is bit-identical to `GW.build_arrays` | `kernel_value` returns exact ones; end-to-end `build_target` zero-curvature branch equals `GW.build_arrays` on `raw/coords/mu/sd/valid/item_ids` | `tests/test_geokernel_v9_wedge.py::test_zero_curvature_and_gain_are_exactly_one`, `::test_zero_curvature_end_to_end_matches_graphwedge_bitwise` | PASS |
| C2b | curvature/gain only from the frozen wedge curvdiff calibration | curvatures `[-0.3187145, 0.6222178, 0.6609480, 0.6450862]`, `gain=0.40509366` from `issue572/curvdiff_stats.json`; calibration coordinate/stats hashes registered | `PROVENANCE.json.calibration`; `geokernel.load_calibration` | PASS |
| C2c | `K>0`, finite, bounded; zero diagonal; crossing-zero continuity; stable SVD perturbation invariance | kernel min `0.6674494`, max `1.4158657`, mean `0.9838327`; enhanced `42.5973%`, damped `57.4027%`; `+1e-6 → -1e-6` max jump `< 1e-5`; self-loop entries removed, output symmetric; degenerate-subspace cosine `> 0.999999` | kernel/self-loop/stable-SVD tests; real target identity | PASS |
| C3 | full unit suite + real `world_size=4` DDP smoke | `47 passed in 76.66s` (includes gradcheck with nonzero curvature gradient, same-degree topology control, zero-weight equivalence, model byte identity); `DDP_OK world=4 loss=1.63077152 coord=0.00829349` | `PYTEST.log`:sha256 `73f7a80d…`; `DDP_SMOKE.log`:sha256 `fcb8afaa…` | PASS |
| C4 | no training | no `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v9_rq`, no `_runs/*graphwedge_geokernel_v9*`, no `results/stage3_T5Train/TIGER_2018_graphwedge_geokernel_v9_rq` | filesystem check (empty) | PASS |

## Kernel / target

- Formula (verbatim #770 v9): `z = Σ_k (c_k/Σ_j|c_j|)(1−r_k²) + 0.5(1−mean r²)`,
  `K = exp(g·tanh z)`; no knot table, no motif branch in the kernel.
- Target: `results/research/issue777/graphwedge_geokernel_v9_coords.npz`,
  sha256 `7468a2ea547174cdfffa2ed5a07006f41a11bcd1707c34c1bec631f42387a3a2`,
  content digest `d146d15417e8628f1eb087b00b7dc029d45294f0d9691dc8a7d8013940e6e63d`,
  9,913 valid nodes (same mask as #501/#751), 230,728 directed motif entries before symmetrisation.
- Identity: `results/research/issue777/graphwedge_geokernel_v9_identity.json`
  sha256 `03e51c678407208c01018930ba288d18c325219882f1598952c4daab448f8325`.
- Stable SVD: `graphcoord.py` sha256 `25442972…` (canonicalising truncation, margin `max(rank+8,2·rank)`),
  `zero_diag.py` sha256 `7bced25e…`; `curvdiff_mixed.py` sha256 `257b0959…` (motif import switched to
  `graphwedge`, formulas unchanged).

## Required invariant → test map

| invariant | test |
|---|---|
| zero-curvature bit equality | `test_zero_curvature_end_to_end_matches_graphwedge_bitwise` |
| crossing-zero continuity | `test_kernel_is_continuous_across_zero_curvature` |
| mixed-sign compatibility | `test_mixed_curvature_has_both_branches_and_is_bounded` |
| entry self-loop removal | `test_weighted_adjacency_removes_self_loops_and_stays_symmetric` |
| same-degree topology control | `test_same_degree_topologies_produce_different_wedge_motifs` |
| curvdiff gradcheck non-zero | `test_curvature_gradient_is_nonzero_and_gradcheck_passes` |
| zero-weight equivalence | `test_graphwedge.py::test_zero_weight_is_the_baseline_path` |
| stable-SVD perturbation | `test_stable_svd.py` (2 tests) |
| real target active/hash-bound | `test_real_target_active_and_hash_bound` |
| `model/*.py` zero diff | `test_model_files_byte_identical` |

## Hypothesis update

- H5 (v9 + stable SVD can replace the v5 lookup kernel with zero-curvature bit equality and all
  invariants) → **RESOLVED** (implementation verified; see tests above).
- H6 (wedge #572 calibration yields an active bounded v9 kernel on the real graph) →
  **SUPPORTED** (min 0.6674 / max 1.4159 / mean 0.9838; not all ones).

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (kernel, stable SVD, calibration adapter, trainer wiring).
2. Necessary tests executed — **yes** (47 passed; logs retained).
3. Required training — **none by issue text** (explicitly forbidden); no run artifact exists.
4. Infra boundary — **yes** (FROZEN; no protected path touched).
5. Remaining executable task — **none** for this implementation-only issue.

Result: **COMPLETED**.
