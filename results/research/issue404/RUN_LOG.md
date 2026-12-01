# Issue #404 - train-only curvature-weight normalizer

- `normalized_row_weights(target, coordinate_valid, train_ids)` now builds the denominator from
  `coordinate_valid & unique(train.parquet target)` only.
- Missing-curvature training rows enter the mean with raw weight 1; fitted rows use
  `1 - 0.2 tanh(c_i)`; weights outside the training set do not affect the denominator.
- Real artifacts: `normalizer_rows=9892`, `normalizer=0.9984176438706885`,
  `train_mean=1.0000000000000002`, `missing_curvature_train=0`.
- Fingerprints recorded: train target count 9892, sha256 of sorted ids, normalizer and row counts.
- Historical #402/R2 171 is preserved; no retrain because the fix changes only the denominator
  (previous training-row mean 1.0000186290).
- Tests: 6 row-weight tests including non-train-row invariance and missing-curvature unit weight.
