# Issue #1079 report - c=0 identity and decision scope

## Fixed defects

| id | repair |
|---|---|
| D1 | `build_targets` now treats `c=0, gain>0` exactly as OFF: direct Phase-1 arrays, zero residual, `target_digest == frozen_digest`, `kernel_active=false`, `kernel_weight_all_one=true`; no SVD rebuild |
| D1b | zero-curvature identity records `requested_gain=0.1`, `effective_gain=0.0`, `zero_curvature=true` |
| D2 | #1078 decision criterion corrected by comment: positive is `full > 2,136` and L3\|L2 improvement; L1/L2 vs v26 are diagnostics, not a hard positive gate |
| D3 | ON difference assertion is now `np.any(on_coords != phase1_coords)` |
| D4 | source scan covers both `v33fix_l3target.py` and `train_rqvae.py`, including `V26` |

## Evidence

| check | result |
|---|---|
| `g=0` | bitwise Phase-1, residual 0, digest `e3aa6819...` |
| `c=0, g=0.1` | bitwise Phase-1, residual 0, digest `e3aa6819...` |
| `c=0` kernel | min=max=1.0, all-one true, active false |
| ON | coords differ, residual nonzero, target digest `14194cfa...` |
| tests | **77 passed** |
| model | 4/4 byte-identical to baseline |

No Stage2/SID/Stage3/Stage4/R2 was run in #1079.

## Decision note

#1078 remains **NEGATIVE_STOP**, but its operative reason is now: full 2,092
is below Phase 1 2,136. The old "L1/L2 below v26" sentence must not be used as
a positive gate, because v33fix intentionally has no v26 L1 path.
