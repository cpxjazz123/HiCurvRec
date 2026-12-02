# Issue #458 run log

- 2026-12-02: read issue; mode `FROZEN` (mechanism-level fix only; no training).
- Moved export-token computation and `export_statistics` after
  `clear_assignment_bias()`.
- Added `assert_export_consistency` before checkpoint, SID, and `train_end`.
- Split epoch-end diagnostics into `biased_collision`, `biased_raw_unique`,
  `biased_occupancy`; zero-eta diagnostics are zero.
- Added `test_export_stats.py`: biased-vs-cleared token repro, statistics
  identity, injected-value failures, write-order static check, zero-eta fields.
- Full candidate tests: `47 passed in 23.99s` (`pytest.txt`).
- Four-rank gloo smoke: exit 0, `DDP_OK world=4` (`ddp_smoke.txt`).
- Commit `7ea257c9f` (fix, tests, evidence).
- No training, Stage2/Stage3, replay, or baseline retraining.
