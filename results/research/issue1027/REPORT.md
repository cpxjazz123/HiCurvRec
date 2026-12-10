# Issue #1027 report — Phase 4 first-segment repair (no training)

## Fixes
1. **Calibrated gain.** `Tk` is rebuilt from each Phase 3 module's
   `load_calibration()["gain"]`: wedge 0.405094, m4 0.116375, m3 0.160922,
   recip 0.468278, ffl 0.198030. The fixed `0.01` is gone; a Tk file without a
   `gain` field is a hard error, and the identity records `tk_gain` plus
   `tk_gain_source="phase3_calibration"`.
2. **Valid-mask consistency.** ffl's calibrated Tk leaves 549 Phase 1-valid rows
   undefined, m4 leaves 1. The rebuild copies `T0` into those rows (residual 0)
   and records `tk_native_valid` and `fallback_rows`; the target uses the Phase 1
   mask and every row is finite. Silent mask forcing is removed; `valid_mask_forced`
   survives only as a diagnostic.
3. **Target statistics recomputed** — see `DIAGNOSIS.md`. `g=0` is still bitwise
   equal to Phase 1 for all five digests.

Note the consequence of using the true calibrated gain: the spectral split is now a
much larger perturbation. Procrustes vs Phase 1 rose from 0.2549/0.0419/0.0478/
0.2506/1.3832 to 1.0316/0.3403/0.2582/0.3184/1.3791. The Phase 4 assumption
("keep the dominant subspace largely intact") is weaker than the fixed-gain run
suggested; this is recorded rather than tuned away.

## Verification
| candidate | tests | DDP gloo 4-rank | CUDA | guard | model diff |
|---|---|---|---|---|---|
| wedge | 49 passed | rc=0 | OK | 8 passed | zero |
| m4 | 51 passed | rc=0 | OK | 8 passed | zero |
| m3 | 54 passed | rc=0 | OK | 8 passed | zero |
| recip | 69 passed | rc=0 | OK | 8 passed | zero |
| ffl | 49 passed | rc=0 | OK | 8 passed | zero |

`gradcheck`/zero-weight/same-degree/mutation coverage comes from the copied Phase 1
suites included in those counts.

## Boundaries
No Stage2, SID, Stage3 or Stage4 was run. `model/*.py` is byte-identical to each
Phase 1 source. No mechanism constant, hyperparameter, protocol or evaluation-set
change; the only mechanism-relevant change is the calibrated Tk gain and the
per-row Tk fallback, both mandated by this issue.
