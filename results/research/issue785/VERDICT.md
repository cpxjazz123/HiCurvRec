# Issue #785 verdict — K_geo v11 diagnosis and implementation (no training)

**INFRA_MODE = FROZEN.** The issue forbids Stage2/SID/Stage3/Stage4/R2; none was run. No public
Infra file was modified (`tools/`, `assets/`, Stage3 trainer, `CLAUDE.md`, skill untouched).

## Acceptance checklist

| id | requirement | actual | evidence | verdict |
|---|---|---|---|---|
| C1 | diagnosis: z composition, map inflection/slope, quantile targets, >10% diff, sign agreement, Procrustes, spectrum | v5 composition correlation `0.99979`/`1.0` vs v10 `0.99756`/`0.99248`; transfer `[-4.5139, -0.7346, 0.5051]`, crossing at `92.71` pct; seven map families scored; Procrustes column `0.000–0.424` | `FIT.json` sha `653de495…`, `CANDIDATES.json` sha `33af35ef…`, `CUBIC.json` sha `625b5f19…`, `DIAGNOSIS.md` | PASS |
| C2 | v11 tree, module, trainer/identity wiring | tree copied file-by-file from v10; added `geokernel_v11_wedge.py` (`830be9f6…`) + test; removed the v10 module/test; changed `train_rqvae.py` (`613bbe66…`) and `target_identity.json` (`e6326888…`) | `PROVENANCE.json` sha `88d5edd5…`, `mechanism_diff` | PASS |
| C3 | `K>0`, zero-diagonal symmetry, `c=0/gain=0 ⇒ K≡1`, continuity, no lookup, Procrustes << 0.385 | `K ∈ [0.16064, 1.16742]`; `(out-out.T).nnz == 0`, no self-loops; `K≡1` exact and bit-identical to `GW.build_arrays`; `K(+c) == K(-c)` exactly and `|K(±1e-6·c) − 1| < 1e-5`; source has no `.npz`/`np.interp`/spline; Procrustes `0.0634` vs v10 `0.3853` | `TARGET_COMPARE.json` sha `a3707af6…`, `BUILD_TARGET.log`, tests | PASS |
| C4 | pytest all pass; 4-rank DDP smoke; `model/*.py` byte-identical | **55 passed** (`PYTEST.log` sha `bb29e8bf…`); **`DDP_OK world=4`** (`DDP_SMOKE.log` sha `909c4614…`); `model_diff: []` vs both the lineage tree and `baseline/TIGER_2018_graphcoord_rq` | logs, `PROVENANCE.json` | PASS |
| C5 | write diagnosis/audit under `results/research/issue785/`, close; no training | all evidence present; no `_runs/*v11*`, no run dir, no `results/stage3_T5Train/*v11*` | filesystem check | PASS |

## Target and kernel

- Target `results/research/issue785/graphwedge_geokernel_v11_coords.npz`
  sha256 `ecb222c63accdd2925112c0570255b1986088489c88b4a8e3955ef0aee0117c4`,
  content digest `8573a1536f21c30a16cf799f639e29f91c8180a0102aee616156dac48f8e4f81`,
  9,913 valid nodes, 230,728 motif entries.
- Identity `results/research/issue785/graphwedge_geokernel_v11_identity.json`
  sha256 `99e4f2fc…`; sidecar `e6326888…` with `path`/`sha256`/`content_digest`/`rule_id` and the
  signed `c/Σ|c|` weights `[-0.1418421, 0.2769146, 0.2941512, 0.2870920]`.
- Kernel field: min `0.160643`, q25 `0.4603`, q50 `0.7466`, q75 `0.8951`, max `1.167423`,
  mean `0.671242`, enhanced `5.65%` / damped `94.35%`; `0.0%` of edges >10% from v5 and `98.35%`
  sign agreement (v10: `65.9%` and `85.2%`).
- Procrustes v11→v5 `0.06340` (scale `0.99799`) vs v10's `0.38531`; shared valid mask `9,913`.

## Deviation from the issue's marginal target (explicit)

The issue lists `enhanced_share 7–10%`; v11 gives `5.65%`. Every candidate that forces this band
moves the neutral crossing onto the calibrated 92.7 percentile and *raises* the target Procrustes
residual above the v10 reference: anchor logistic `7.77%` → `0.4156`; cubic-logistic `7.36%` →
`0.4236`; envelope-pinned `7.29%` → `0.3921`. The other two bands are met
(`q50 0.7466 ∈ [0.72, 0.76]`, `mean 0.6712 ∈ [0.65, 0.69]`). The Procrustes criterion is the
causal one for the training target, so v11 keeps the affine transfer and records the deviation
(candidate table included) rather than trading away the target. H13 states this conflict.

## Knowledge increment

- H12 RESOLVED: v10's mismatch is the signed 1.0 block term plus the forced `m(0)=0`/`τ=3`;
  the v5 composition with an affine calibrated transfer reproduces the v5 coordinates 6.1×
  better than v10 while remaining lookup-free.
- H13 SUPPORTED: for this kernel family the marginal enhanced-share band and the coordinate
  Procrustes criterion conflict; future reviews should not require both simultaneously.
- H14 UNTESTED: whether the v11 target clears the `2,451` recall gate requires the second-segment
  run issue; this issue forbids training.

## Close-out checks (skill §6.4)

1. Production code implemented — **yes** (kernel, gain continuity, trainer/identity wiring; no stub).
2. Necessary tests executed — **yes**, 55 passed with logs; DDP smoke exit 0.
3. Required training — **none by issue text** (explicitly forbidden); no run artifact exists.
4. Infra boundary — **yes** (FROZEN; only the candidate tree and issue evidence written).
5. Remaining executable task in this issue — **none**.

Result: **COMPLETED**.
