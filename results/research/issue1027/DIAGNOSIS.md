# Diagnosis (issue #1027 fix)

## Defect 1 — fixed gain
Phase 4's `Tk` was built at `gain=0.01`, not the calibrated v23 gain, so it measured
a weakened kernel. Rebuilt from each Phase 3 module's `load_calibration()["gain"]`
(read-only) and now required: a missing `gain` in the Tk file is a hard error, and
the identity records `tk_gain` + `tk_gain_source="phase3_calibration"`.

## Defect 2 — valid masks
ffl's calibrated Tk leaves 549 Phase 1-valid rows undefined; m4 leaves 1. The rebuild
copies `T0` into those rows (residual 0) and stores `tk_native_valid` and
`fallback_rows`; the target uses the Phase 1 mask, and the fallback rows are finite
and tested. Mask forcing is no longer the mechanism: every Phase 1 valid row has a
defined Tk value.

## Target statistics after the fix

| motif | tk_gain | fallback rows | Procrustes vs Phase 1 | vs v23 | top-8 energy | valid | finite |
|---|---:|---:|---:|---:|---:|---:|---|
| wedge | 0.405094 | 0 | 1.0316 | 0.3120 | 0.5260 | 9913 | True |
| m4 | 0.116375 | 1 | 0.3403 | 0.2246 | 0.6671 | 9755 | True |
| m3 | 0.160922 | 0 | 0.2582 | 0.0027 | 0.3768 | 7852 | True |
| recip | 0.468278 | 0 | 0.3184 | 0.0255 | 0.2796 | 2052 | True |
| ffl | 0.198030 | 549 | 1.3791 | 0.1959 | 0.3808 | 7432 | True |

`g=0` remains bitwise equal to the Phase 1 frozen digests for all five.
