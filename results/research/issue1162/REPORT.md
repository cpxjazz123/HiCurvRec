# Issue #1162 report - v61 D1-D7 repair

## D1 target identity

Rebuilt the target with the signed-weight repair. Final target identity,
`REPORT.md`, `STATUS.json`, `source_hashes.txt`, and `MODULE_CHECKS.json` now
agree:

- T0 `bc09e02f...`, T_kappa `2e78078b...`, digest `bbb04f2d...`;
- eta `0.7120894225`, t `0.5000000000`, edges 3,578, valid 2,052;
- target `.npz` SHA `7d10e4b7...`.

## D2 export adapter

`tools/stage2_identity/export_check.py` now discovers `v60_export.py` **or**
`v61_export.py`, normalizes `assert_frozen_l1`/`assert_frozen_l12`, and raises
when a tree declares a v61 adapter but none exists. No silent plain-`RQVAE`
fallback. Stage2 identity tests: 14 passed.

## D3 tests/hashes

`pytest_v61.log` exists and records **77 passed**; `MODULE_CHECKS.json` hashes
were recomputed from the final files.

## D4/D5 zero flow and skipif

Added full 3-column SID zero-flow equality against Phase 1; host-dependent tests
have `pytest.mark.skipif` guards.

## D6/D7 Spearman and anti-idle

Signed monotonic weights `exp(-eta*kappa)` replace `exp(-eta*|kappa|)`.
Measured degree confounds:

- Pearson `0.0519684904`;
- Spearman `0.0512591990`;
- both <= 0.3.

Anti-idle diagnostics: relative target norm `0.0814805892`, moved fraction
`0.1592420883`, `lambda_max=2.0`, `lambda2=2.0`.

## Boundary

No Stage2/SID/Stage3/Stage4/R2 training/evaluation, rerank, or tuning.
