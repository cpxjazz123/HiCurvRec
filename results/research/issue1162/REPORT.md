# Issue #1162 report - v61 audit fixes

## D1 target identity

The final target is the reciprocal-graph signed-weight diffusion target:
`eta=0.7120894225`, Pearson `0.05196849`, Spearman `0.05125920`,
`T0=bc09e02f...`, `T_kappa=2e78078b...`, digest `bbb04f2d...`,
target SHA `7d10e4b7...`. `target_identity.json`, `STATUS.json`, `REPORT.md`,
`VERDICT.md`, `CHECK_1.md`, `MODULE_CHECKS.json`, `source_hashes.txt`, and the
tracked `.npz` now agree. `FINAL_AUDIT.json` records the audited base head.

## D2 generic export adapter

`tools/stage2_identity/export_check.py` now discovers `v61_export.py`, loads
it after the trainer, and normalizes `assert_frozen_l1` /
`assert_frozen_l12`. A tree declaring `v61_wiring` or `v61_export` but lacking
the adapter raises; there is no plain-`get_indices` fallback. Regression test:
`test_v61_adapter_is_discovered_and_missing_adapter_refuses`.

## D3/D4/D5 tests

- `tests/pytest_v61.log`: **77 passed** on the final tree.
- `tools/stage2_identity/tests`: **14 passed**.
- `MODULE_CHECKS.json` hashes every listed file; the missing log is now
  tracked via explicit `.gitignore` exceptions.
- Zero-flow full 3-column SID test reproduces Phase 1.
- Host-dependent tests carry `pytest.mark.skipif` on Phase-1 ckpt/SID and graph
  assets, so clean checkouts skip rather than fail.

## D6/D7 degree gate

The unsigned absolute weights had Spearman `0.322760`, above the hard 0.3
gate. The final mechanism uses signed monotonic weights `w=exp(-eta*kappa)`,
with Pearson `0.05196849` and Spearman `0.05125920`. The code hard-checks both.
Anti-idle metrics are recorded: relative target norm `0.08148059`, moved
fraction `0.15924209`, `lambda_max=2.0`, `lambda2=2.0`.

## Boundaries

No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, or tuning was run.
