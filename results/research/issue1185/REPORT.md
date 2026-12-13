# Issue #1185 - unify #1184 full logs and source-mismatch coverage

## Fixed

- `issue1184/pytest_full.txt` and `pytest_v63_full.txt` are the same canonical
  full-suite log: `98 passed in 42.05s`.
- `test_v63_freeze.py` has one `test_git_head_missing_metadata_fails_closed`;
  the duplicate definition is removed.
- `_assert_source_matches_head()` is called from `_require_source_identity()`
  for formal workspace runs, and a new test exercises that integration path.
- All issue1181-1185 receipts use the same `.txt` logs:
  full `98 passed in 42.05s`, targeted `23 passed in 38.26s`, receipt
  `4 passed in 0.15s`.

## Verification

| check | result |
|---|---|
| full candidate suite | `98 passed in 42.05s` |
| targeted v63 tests | `23 passed in 38.26s` |
| receipt tests | `4 passed in 0.15s` |
| duplicate negative test | removed |
| source mismatch startup path | covered |
| training/eval | not run |

No Stage2 launch, training, Stage3/4/R2, replay, rerank or postprocess.
