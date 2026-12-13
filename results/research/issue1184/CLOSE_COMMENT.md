## #1184 repaired (Stage-2 only, no training)

- `issue1181`-`issue1183` receipts and logs now agree exactly: full **97 / 18.34s**, targeted **22 / 17.92s**, receipt **4 / 0.13s**.
- `issue1180/STATUS.json` now records `training=true`, `stage2=true` for the historical 1,000-epoch failed-export run, without changing metrics.
- Added negative fail-closed tests for missing Git metadata and source-snapshot mismatch.
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation.
