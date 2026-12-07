# Issue #799 verdict — K_geo v13 on graphrecip, implementation complete, training not run

**INFRA_MODE = FROZEN.** No other tree, no `model/*.py`, no frozen protocol change. No Stage2
training, SID export/admission, Stage3, Stage4 or R2 upload.

## Acceptance checklist

| id | requirement | evidence | result |
|---|---|---|---|
| C1 | baseline SHA, copy manifest, per-file SHA-256, mechanism diff, frozen input SHA, model zero diff, sidecar keys | `PROVENANCE.json`: 14 identical / 2 modified / 0 missing; `model/*.py` 4/4 byte-equal; frozen hashes match; sidecar `path`/`sha256`/`content_digest` | **PASS** |
| C2 | zero-curvature `K≡1` + bit-identical `GR.build_arrays`; `c→0` both signs; `g→0+`; positive/mixed compat; no branch/lookup/`K_-·K_+`/`+1`; positive bounded; zero-diag symmetric; stored-order CSR | `PYTEST.log` 56 passed: `test_zero_curvature_end_to_end_matches_graphrecip_bitwise`, `test_kernel_is_continuous_at_zero_curvature_for_both_signs`, `test_kernel_is_continuous_as_gain_goes_to_zero`, `test_mixed_sign_regime_is_the_v11_asymmetric_kernel`, `test_weighted_adjacency_*`, `test_stable_svd.py` | **PASS** |
| C3 | target + identity + sidecar; K distribution, `alpha`, zero drift; full pytest; real `world_size=4` DDP smoke | target sha `0cdccbb0…`, digest `1147c0ff…`, 2,052 valid; `alpha=1.0`, K `[0.1401, 1.2291]` mean `0.7194`, drift 0.0; `DDP_OK world=4` | **PASS** |
| C4 | no training; evidence in `results/research/issue799/`; issue closed | this directory; no `_runs`, SID, Stage3 logs | **PASS** |

## Result

`COMPLETED` as a Part-1 implementation: the #796/#797 kernel is reproduced verbatim with the
graphrecip calibration bound. At this calibration `alpha = 1.0` (negative mass `0.7444`), so the
field is the frozen v11 asymmetric map: kernel `[0.1401, 1.2291]`, mean `0.7194`, 98.07% damped —
materially different from v9's tanh field (`[0.6261, 1.5967]`, mean `1.0706`), Procrustes `0.8213`
on the shared 2,052 items.

Risk recorded, not acted on: the migration's affine envelope is damping-dominated on the reciprocal
score (heavy negative tail, `z` q50 `-0.9645`, min `-14.52`). The issue prescribes the formula
unchanged; the authorised Stage2/3 run (next segment) decides whether the damped reciprocal field
helps or removes signal. `H4` stays `OPEN`.
