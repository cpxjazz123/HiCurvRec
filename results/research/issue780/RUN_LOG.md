# Issue #780 run log — v9 vs v5 diagnosis + K_geo v10 implementation (no training)

**INFRA_MODE = FROZEN.** Issue text (`results/research/issue780/ISSUE_BODY.md`) explicitly forbids
Stage2, SID export/admission, Stage3 and Stage4 in this issue: "严禁在本 Issue 内启动 Stage2、SID
导出/准入、Stage3 或 Stage4 训练". Implementation + unit tests + `world_size=4` DDP smoke only.

## Timeline (2026-12-07, +11:00)

| time | step | artifact |
|---|---|---|
| 01:34 | issue body frozen | `ISSUE_BODY.md` |
| 01:38 | white-box v9 vs v5 diagnosis over 230,728 wedge edges | `diagnose.py`, `DIAGNOSIS.log`, `DIAGNOSIS_V9_VS_V5.json`, `DIAGNOSIS.md` |
| 01:39 | red state before the target exists | `PYTEST_RED.log` (target hash-bound test fails) |
| 01:40 | v10 target built from the frozen #572 calibration | `build_target.py`, `BUILD_TARGET.log`, `graphwedge_geokernel_v10_coords.npz`, `graphwedge_geokernel_v10_identity.json`, tree `target_identity.json` |
| 01:41 | unit suite green | `PYTEST.log` |
| 01:41 | 4-rank gloo smoke | `DDP_SMOKE.log` |
| 10:12 | provenance manifest regenerated at HEAD `da1abb493` | `provenance.py`, `PROVENANCE.log`, `PROVENANCE.json` |
| 10:13 | v10 vs v5 kernel/target comparison | `compare_v10.py`, `V10_COMPARISON.log`, `V10_COMPARISON.json` |
| 10:14 | unit suite re-run on the current tree | `PYTEST.log` (51 passed, 128.17 s) |
| 10:14 | 4-rank DDP smoke re-run with command/version header | `DDP_SMOKE.log` (`DDP_OK world=4`) |

Each long command was redirected to a file before it started. Nothing was written to `/tmp`
(§86). No public Infra file (`tools/`, `assets/`, Stage3 trainer, `CLAUDE.md`, skill) was modified;
`git status --porcelain -- tools/ assets/manifest.json stage3_T5Train/ .agent/ CLAUDE.md` is empty
apart from a pre-existing untracked `tools/setup/` that this issue did not create.

## Root-cause diagnosis (first step)

`deterministic` comparison on the same 230,728 motif edges with the same stable SVD and the same
#572 calibration:

- v5 kernel `[0.1606, 0.6719, 1.2270]`, enhanced 7.29% / damped 92.71%;
  v9 kernel `[0.6674, 0.9838, 1.4159]`, enhanced 42.60% / damped 57.40%.
- Field correlation: Pearson `0.0016`, Spearman `0.0488` (log-space Pearson `0.0070`);
  79.52% of edges differ by >10%, 40.84% disagree on the enhance/damp side.
- 51,840 far Block-0 wedges (`d0 ≥ 8`): v5 mean `K = 0.2522`, v9 `1.0077`; v9's floor
  `exp(-g) = 0.6669` is reached by 0% of edges.
- `q25(D_full) = 3.917`; the far Block-0 mean `s_abs = -5.741`, so the joint term v5 used is
  exactly the missing suppression; v9 has no joint term.
- Target coordinates: Procrustes of v9 onto v5 residual `0.869` (scale 0.495), i.e. a materially
  different target, consistent with the Stage3 layer split (v9 `L2|L1 0.3493` vs v5 `0.3728`
  despite v9 `L3|L2 0.7563` vs `0.7187`).

Conclusion: H-A supported (kernel field), H-B refuted (same SVD/calibration/motif,
`model/*.py` byte-identical), H-C bounded (single-seed rule forbids a noise re-run).

## Mechanism (second step)

`K_geo v10` = `exp(g·m(z))` with
`z = 2.0·s_abs + 0.5·s_global + 1.0·s_block`,
`s_abs = 1 − (D_full/q25(D_full))²`, `s_global = 1 − mean_k (d_k/σ_k)²`,
`s_block = Σ_k (c_k/Σ|c|)(1 − (d_k/σ_k)²)`,
`m(z) = P − (P+Q)·sigmoid(−(z−z0)/τ)`, `z0 = τ·ln(P/Q)`, `P=0.5`, `Q=4.0`, `τ=3.0`.
No lookup table, no motif branch, no binary switch. Strict `K≡1` at `Σ|c|=0` or `g=0`, bit-identical
to `GW.build_arrays` end to end.

Real target: 9,913 valid nodes, kernel `[0.2058, 1.1284]`, q25/q50/q75
`0.5168 / 0.8769 / 0.9911`, mean `0.7533`, enhanced `22.08%` / damped `77.92%`.
Against v5: Pearson `0.9878`, Spearman `0.9925`, sign disagreement `14.79%`, Procrustes residual
`0.385` (scale 0.923) versus v9's `0.869`.

## Forbidden operations (issue text)

Stage2 (1000 epochs), SID export/admission, Stage3 (T5 150 epochs), Stage4: **not run**.
No `results/stage2_RQ-VAE/TIGER_2018_graphwedge_geokernel_v10_rq`, no
`results/stage2_RQ-VAE/_runs/*graphwedge_geokernel_v10*`, no
`results/stage3_T5Train/*geokernel_v10*`.

## Acceptance checklist

| id | requirement | status |
|---|---|---|
| C1 | diagnosis report; baseline SHA, copy manifest, per-file SHA, mechanism diff, frozen inputs; `model/*.py` zero diff; canonical sidecar keys | `DIAGNOSIS.md` + `PROVENANCE.json` + tree `target_identity.json` |
| C2 | analytic formula, pure-manifold `c`, strict zero-curvature degeneracy, positive/bounded, kernel distribution | `CONTRACT.md` + `V10_COMPARISON.json` + identity |
| C3 | full invariant suite + real 4-rank DDP smoke | `PYTEST.log` + `DDP_SMOKE.log` |
| C4 | no Stage2/SID/Stage3/Stage4 | filesystem check (empty) |
