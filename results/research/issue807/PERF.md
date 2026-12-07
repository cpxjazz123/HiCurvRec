# Issue #807 — Stage2 performance finding and fix

## Observation

The fixed candidate (`8a60a46b0dfb`) ran its first formal Stage2 epoch in
`282.264 s` (metrics row `epoch=1`, `run_id=stage2_49ba91ca54c24882849595bd00c3f31a`).
At that rate the required 1000 epochs would take ~78.4 hours.

Root cause: `drqcl.info_nce` built the known-positive mask with a Python double loop
over the 4096×4096 pair batch, calling `.item()` on every positive id. That is
16.7M device synchronisations per epoch.

## Change (performance only; no mechanism change)

- Added `drqcl.build_known_matrix(num_items, pairs)`: one dense `bool` membership
  table (9922×9922, ~98 MB) built on CPU once and moved to the device.
- Added `drqcl.build_known_mask(...)`: a single advanced-index gather
  `matrix[anchor_ids][:, positive_ids]`.
- `info_nce` now accepts the optional `known_matrix`; the fallback path uses the
  same membership semantics without per-element GPU synchronisation.
- `train_rqvae.py` builds the matrix once from the frozen training pairs and passes it.
- Added `tests/test_drqcl.py::test_known_matrix_mask_matches_reference` and
  `test_info_nce_dense_matrix_matches_dict`.

The mask is exactly the previous predicate:
`known[row, col] = positive_ids[col] in known_positives[anchor_ids[row]]`.
No hyperparameter, loss weight, temperature, pair set, residual/quantizer or
training schedule changed.

## Verification

- `pytest tests -q`: `9 passed`.
- Batch-4096 equivalence: mask identical (`True`, 8282 true entries); dense and
  dict `info_nce` values identical (`9.77677059173584`).
- Timing on the same batch: dense path `0.335 s` vs the old loop's `282.264 s`
  per training epoch (GPU forward/backward included).

The first epoch after the change must reproduce the old loss/recon/info-NCE
values (`2.85658345 / 0.38810945 / 8.228247`) before the 1000-epoch run is accepted.
