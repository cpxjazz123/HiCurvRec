# Issue #1185 checks

| requirement | evidence |
|---|---|
| #1184 two full logs identical | `pytest_full.txt` and `pytest_v63_full.txt`, both `98 / 42.05` |
| duplicate negative test removed | single `test_git_head_missing_metadata_fails_closed` |
| source mismatch on startup path | `_require_source_identity` calls `_assert_source_matches_head`; integration test |
| canonical test logs | full 98/42.05, targeted 23/38.26, receipt 4/0.15 |
| training/eval forbidden | not run |
