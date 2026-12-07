# Issue #794 run log — K_geo v12 curvature-adaptive kernel on graphm3 (no training)

**INFRA_MODE = FROZEN.** Implementation-only: no Stage2/SID/Stage3/Stage4/R2 was run.

## Copy and modules

- Tree copied file-by-file from `stage2_RQ-VAE/graphcoord/TIGER_2018_graphm3_rq`; `model/*.py`
  byte-identical (`PROVENANCE.json`: `model_diff: []`).
- Added `curvdiff_m3.py`, `zero_diag.py`, `geokernel_v12_m3.py`, its test; `graphcoord.py` keeps
  every m3 frozen constant and gains the stable canonicalising `truncated_svd`
  (+`DEGENERATE_RTOL`); `train_rqvae.py` rewired (`ARM_NAME = TIGER_2018_graphm3_geokernel_v12_rq`).

## Mechanism

One continuous analytic kernel: `alpha = clip(Σ relu(-c)/Σ|c| / A_ref, 0, 1)` chooses between the
v7 balanced median-centred map (`alpha=0`, `q50` scale) and the v11 asymmetric affine map
(`alpha=1`, `q25` scale), with the two scales blended by the same weight. No motif branch, no
lookup, no double kernel, no `+1` head; `A_ref` is the frozen wedge calibration's negative mass.

## Diagnosis (pre-implementation)

`diagnose.py` builds the v12 kernel field and target on three frozen calibrations and compares
with the archived references: graphm3 vs v7 (`alpha=0`, Procrustes **1.2e-15**, field max abs 0),
graphwedge vs v11 (`alpha=1`, Procrustes **0.0**, field max abs `2.2e-13`), graphm4 vs v11
(diagnostic; all-positive ⇒ balanced regime, Procrustes `0.246`). Both required residuals are far
below `0.05`.

## Implementation finding (motif CSR ordering)

`GM3.triangle_adjacency` returns an **unsorted** CSR (wedge and square motifs are sorted). A
weight-application pattern that sorts a copy after computing the block rows attaches weights to the
wrong columns. v12 applies weights in the stored order and pins that with a regression test. The
consequence for the earlier v11 graphm3 arm is recorded in `DIAGNOSIS.md`/`VERDICT.md`: its
`2,297` measurement used a permuted field, so it is not a valid test of the intended v11-m3
kernel; graphwedge/graphm4 were unaffected.

## Verification

- Red-before-green: first suite `4 failed / 53 passed` before the target existed
  (`PYTEST_RED.log`; the two continuity/regime assertions were then corrected to the adaptive
  semantics).
- Target `results/research/issue794/graphm3_geokernel_v12_coords.npz` sha256 `7a56959f…`, digest
  `a0955d49…` (identical digest to the v7 target), 7,852 valid, 146,894 directed entries; kernel
  `[0.855169, 1.123861]`, q25/q50/q75 `0.90783/0.98543/1.07575`, mean `0.990809`, enhanced
  `47.61%` / damped `52.39%`; `negative_mass 0.0`, `asymmetry 0.0`; identity `6b267f45…`, sidecar
  `e7ac98f3…`; Procrustes vs v7 `1.2e-15` (`TARGET_COMPARE.json`).
- Full suite **`59 passed`** (`PYTEST.log`); 4-rank gloo smoke **`DDP_OK world=4`**
  (`DDP_SMOKE.log`).

## Forbidden operations

Stage2, SID export/admission, Stage3, Stage4, R2: **not run**. No parameter refit or tuning.
