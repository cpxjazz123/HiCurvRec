## Post-close audit follow-up (non-blocking observations)

The late independent audit also flagged two non-blocking wording issues; both are now fixed without changing the target:

- `beta_nonzero_coverage_items` is now the integer item count `1,586`; the
  fraction remains as `beta_nonzero_coverage_fraction = 0.7729044834`.
- `beta_too_high` and `tl_too_large` now compare the strict per-component
  maximums (`beta_max <= 0.9`, `max(t*lambda2) <= 20`) as the issue states;
  `beta_bad_coverage` / `tl_bad_coverage` remain as diagnostics.

Target SHA is unchanged: `e49da2f50b9d4bedc6e6c042bc169f7c0bc3a5f3e2761ec74b7f35e11bf99f02`.
Final tests after the edit: target 12 passed; full tree 76 passed. No training.
