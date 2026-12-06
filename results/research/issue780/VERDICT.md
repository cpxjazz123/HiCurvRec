# Issue #780 verdict — v9 vs v5 diagnosis and K_geo v10 implementation (no training)

**INFRA_MODE = FROZEN.** Implementation-only issue: the text explicitly forbids Stage2, SID
export/admission, Stage3 and Stage4, and none was run. No public Infra file was modified
(`git status --porcelain -- tools/ assets/manifest.json stage3_T5Train/ .agent/ CLAUDE.md` is
empty for this issue; the pre-existing untracked `tools/setup/` is not ours).

Baseline Git SHA for the copy: `da1abb49321a2b7b4cad47f72bbb07971d58c985` (`PROVENANCE.json`).

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1a | white-box `v9` vs `v5` diagnosis report | Pearson `0.0016` / Spearman `0.0488`; 79.52% edges >10% apart, 40.84% sign-disagree; 51,840 far Block-0 wedges mean `K` v5 `0.2522` vs v9 `1.0077`; `q25(D_full)=3.917`, far `s_abs=-5.741`; v9 floor `0.6669` reached by 0% of edges; Procrustes residual v9→v5 `0.869` | `DIAGNOSIS.md`, `DIAGNOSIS_V9_VS_V5.json` sha256 `ccf410ed…` | PASS |
| C1b | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, frozen input SHA; `model/*.py` zero diff; canonical `target_identity.json` keys | source `graphcoord/TIGER_2018_graphwedge_rq`; `model_diff=[]`, byte-identical; added `geokernel_v10_wedge.py`, `curvdiff_mixed.py`, `zero_diag.py`, `tests/test_geokernel_v10_wedge.py`, `tests/test_stable_svd.py`, sidecar; changed `graphcoord.py` (stable SVD, sha `25442972…`) and `train_rqvae.py`; calibration `287502766…` (coords) / `c4ee4281…` (stats); sidecar uses `path`/`sha256`/`content_digest`/`rule_id` with signed weights `[-0.1418421, 0.2769146, 0.2941512, 0.2870920]` | `PROVENANCE.json` sha256 `3d5f6de4…`; tree `target_identity.json` sha256 `6c3ea309…` | PASS |
| C2a | analytic formula documented, no lookup table, pure-manifold `c`/`g` | `K=exp(g·m(z))`, `z=2.0·s_abs+0.5·s_global+1.0·s_block`; `m` = bounded asymmetric logistic; `c=[-0.3187145, 0.6222178, 0.6609480, 0.6450862]`, `g=0.40509366` from `issue572` only; no `.npz` knot map, no motif branch, no binary switch | `CONTRACT.md`; `tests/test_geokernel_v10_wedge.py::test_lookup_table_is_absent` | PASS |
| C2b | strict zero-curvature degeneracy `K≡1`, bit-identical to `GW.build_arrays` | `kernel_value` returns exact ones for `Σ|c|=0` or `g=0`; end-to-end `build_target` zero branch equals `GW.build_arrays` on `raw/coords/mu/sd/valid/item_ids` | `::test_zero_curvature_and_gain_are_exactly_one`, `::test_zero_curvature_end_to_end_matches_graphwedge_bitwise` | PASS |
| C2c | `K>0`, finite, bounded, zero diagonal, crossing-zero continuity, released far-edge floor | real target `[0.2058, 1.1284]`, q25/q50/q75 `0.5168/0.8769/0.9911`, mean `0.7533`, enhanced `22.08%` / damped `77.92%`; far test rows `<0.30` and `>0.15`, below `exp(-g)`; `+1e-6→-1e-6` jump `<1e-5`; self-loops dropped, output symmetric | identity sha256 `d02e6dea…`; `V10_COMPARISON.json` sha256 `726b70c5…`; kernel tests | PASS |
| C3 | full invariant suite + real `world_size=4` DDP smoke | **`51 passed in 128.17 s`**; **`DDP_OK world=4 loss=1.63077152 coord=0.00829349`** (torch `2.8.0+cu128`, py `3.9.25`, gloo) | `PYTEST.log` sha256 `8f051377…`; `DDP_SMOKE.log` sha256 `c0dc936b…` | PASS |
| C4 | no Stage2 / SID / Stage3 / Stage4 | no `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq`, no `_runs/*graphwedge_geokernel_v10*`, no `results/stage3_T5Train/*geokernel_v10*` | filesystem check (all `No such file or directory`) | PASS |

## Kernel / target

- Formula (this issue): `z = 2.0·s_abs + 0.5·s_global + 1.0·s_block`,
  `s_abs = 1−(D_full/q25(D_full))²`, `s_global = 1−mean_k(d_k/σ_k)²`,
  `s_block = Σ_k (c_k/Σ|c|)(1−(d_k/σ_k)²)`,
  `m(z) = P−(P+Q)·sigmoid(−(z−z0)/τ)`, `z0 = τ·ln(P/Q)`, `P=0.5`, `Q=4.0`, `τ=3.0`,
  `K = exp(g·m)` ⇒ `K ∈ (0.1979, 1.2245)` at the frozen gain. `m(0)=0` exactly.
- Real target: `results/research/issue780/graphwedge_geokernel_v10_coords.npz`,
  sha256 `9909529d111c1fdc4ba61f0f3ea0c38519319a37654f81214f1dabbc481cedc4`,
  content digest `4b8c1b35596be3aa098f7b701e8f98479ac32c6c2a008dbce77e79bbaeb01cfd`,
  9,913 valid nodes (same mask), 230,728 directed motif entries before symmetrisation.
- Kernel field versus v5 on those edges: Pearson `0.9878`, Spearman `0.9925`, sign disagreement
  `14.79%`, Procrustes residual `0.385` (scale `0.923`) — against v9's `0.869`. The v10 field is
  therefore not a copy of v5 (it still differs in 65.9% of edges by >10%) but recovers the joint
  suppression v9 lost.
- Production hashes: `geokernel_v10_wedge.py` `79d5e0cc…`, `graphcoord.py` `25442972…` (identical
  to #751/#777 stable SVD), `zero_diag.py` `7bced25e…`, `curvdiff_mixed.py` `257b0959…`.

## Module → test map (MODULE_CHECKS equivalent)

| module | tests | count |
|---|---|---:|
| `geokernel_v10_wedge.py` (kernel, target, identity) | `tests/test_geokernel_v10_wedge.py` | 13 |
| stable SVD (`graphcoord.truncated_svd`, `zero_diag`) | `tests/test_stable_svd.py` | 2 |
| `graphcoord.py` known answers / gradient / mutations / reference | `test_graphcoord_known.py`, `test_graphcoord_grad.py`, `test_graphcoord_mutation.py`, `test_reference.py` | 8/6/7/5 |
| `graphwedge.py` motif + zero-weight path | `tests/test_graphwedge.py` | 7 |
| `train_rqvae.py` wiring | `tests/test_trainer_wiring.py` | 3 |
| total | | **51** |

## Invariant → test

| invariant | test |
|---|---|
| zero-curvature bit equality | `test_zero_curvature_end_to_end_matches_graphwedge_bitwise` |
| crossing-zero continuity | `test_kernel_is_continuous_across_zero_curvature` |
| all-positive / mixed-sign compatibility | `test_all_positive_curvature_keeps_near_edges_mild`, `test_mixed_curvature_has_both_branches_and_is_bounded`, `test_far_edges_are_damped_below_v9_floor` |
| amplitude limits `m(0)=0`, `m(±∞)`, monotone | `test_amplitude_map_is_asymmetric_and_zero_at_zero` |
| no lookup table / no knot npz | `test_lookup_table_is_absent` |
| entry self-loop removal and symmetry | `test_weighted_adjacency_removes_self_loops_and_stays_symmetric` |
| same-degree topology control | `test_same_degree_topologies_produce_different_wedge_motifs` |
| `curvdiff` gradcheck non-zero | `test_curvature_gradient_is_nonzero_and_gradcheck_passes` |
| zero-weight equivalence | `test_graphwedge.py::test_zero_weight_is_the_baseline_path` |
| stable-SVD perturbation | `test_stable_svd.py` (2) |
| real target active + hash-bound | `test_real_target_active_and_hash_bound` |
| `model/*.py` zero diff | `test_model_files_byte_identical` |
| real 4-rank DDP | `DDP_SMOKE.log` |

Independent-reference note: the new kernel is a closed-form analytic map, so its independent
reference is the closed-form ground truth asserted in the tests (limits `m(0)=0`, `m(→±∞)=P/−Q`,
monotonicity, the exact `exp(±g·Q/P)` bounds, bit-exact ones at zero curvature), not a second copy
of the production code. The inherited pipeline keeps its own `graphcoord_reference.py` +
`tests/test_reference.py` (5 tests) and 7 mutation cases in `tests/test_graphcoord_mutation.py`,
all passing. Paper anchor: the wedge motif supervision is inherited (#500/#501) and the curvature
calibration is frozen from `issue572`; this issue adds no new paper equation and no new supervision
term — it is a within-family kernel refinement, so the #121 scope gate is not re-opened.

## Hypothesis update

- H7 (v9's regression is caused by the dropped joint `D_full` term plus the symmetric `tanh`
  floor) → **SUPPORTED** (`DIAGNOSIS_V9_VS_V5.json`).
- H8 (joint scale + bounded asymmetric logistic recover the v5 damping range analytically) →
  **SUPPORTED** (kernel `[0.2058, 1.1284]`, far wedges `<0.30`, correlation `0.988` with v5).
- H9 (does it recover the missing hits on Stage3 recall?) → **UNTESTED by design**; the issue
  forbids training and defers to the second-segment run issue.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (kernel, calibration adapter, stable SVD, trainer wiring,
   target identity binding; no stub, no reference-only path).
2. Necessary tests executed — **yes**, 51 passed with logs retained; DDP smoke `exit=0`.
3. Required training — **none by issue text** (explicitly forbidden); no run artifact exists.
4. Infra boundary — **yes** (FROZEN; protected paths untouched, `model/*.py` byte-identical to
   the copy origin).
5. Remaining executable task in this issue — **none**.

Result: **COMPLETED**.
