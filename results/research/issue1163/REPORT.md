# Issue #1163 report - v61 evidence/test audit fixes

## F1 test logs

`.gitignore` now explicitly unignores the two required logs. Both are tracked
and contain the real final test output:

- `stage2_RQ-VAE/TIGER_2018_graphrecip_v61_l3diff_rq/tests/pytest_v61.log`:
  **81 passed**
- `results/research/issue1162/pytest_stage2_identity.log`: **14 passed**

`MODULE_CHECKS.json` and `source_hashes.txt` were regenerated from the tracked
files; no phantom hashes remain.

## F2 lambda2 semantics

`target_identity.json` now distinguishes:

- `lambda2 = 0.0`: true second-smallest eigenvalue (algebraic connectivity),
  computed with `eigsh(k=2, which="SM")`;
- `lambda_second_largest = 1.9999999999999973`: second-largest `LM` value;
- `components = 235`, `largest_component = 1,456`;
- `moved_fraction_tolerance = 1e-12`.

`heat_apply` now hard-gates the observed curvature Laplacian maximum against
the zero-curvature upper bound (`+1e-10`); a regression test covers rejection.
The target `.npz` is deliberately not rebuilt and keeps SHA `7d10e4b7...`.

## F3/F4 tests

- The largest-component heat test is `skipif`-guarded on the host forward graph.
- A plain `RQVAE.get_indices` export is now a regression test: its L1/L2 columns
  are rejected by `assert_frozen_l12`.
- `REPORT.md` now records the target `.npz` as tracked, not local.

## Boundaries

No Stage2/SID/Stage3/Stage4/R2 training, evaluation, rerank, or tuning was run.
