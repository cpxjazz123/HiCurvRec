# Issue #1184 - receipt counts, historical training state and negative SHA tests

## Fixed

1. **Canonical test evidence:** issue1181-1184 now use the same `.txt` logs:
   full `98 passed in 42.05s`, targeted `23 passed in 38.26s`, receipt
   `4 passed in 0.15s`. `STATUS.json`, `REPORT.md`, `RUN_LOG.md` and both
   full-log filenames match those numbers.
2. **Historical training state:** `issue1180/STATUS.json` now records
   `training=true` and `stage2=true` for the historical 1,000-epoch v63 run,
   consistent with `STAGE2_RESULT.json` and `RUN_LOG.md`; metrics are unchanged.
3. **Negative binding tests:** added direct fail-closed tests for missing git
   metadata, workspace commit mismatch, and source snapshot mismatch in
   `test_v63_freeze.py`; `test_completion_receipt.py` covers missing git status.

## Verification

| check | result |
|---|---|
| full candidate suite | `98 passed in 42.05s` |
| targeted v63 tests | `23 passed in 38.26s` |
| receipt tests | `4 passed in 0.15s` |
| historical run | training=true, stage2=true, export failed |
| training/eval | not run in this issue |

`model/*.py` is unchanged; no Stage3/4/R2, replay or postprocess.
