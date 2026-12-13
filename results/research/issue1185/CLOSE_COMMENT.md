## #1185 closeout

- Made `issue1184/pytest_full.txt` and `pytest_v63_full.txt` byte-identical:
  `98 passed in 42.05s`.
- Removed the duplicate `test_git_head_missing_metadata_fails_closed`.
- Wired `_assert_source_matches_head()` into `_require_source_identity()` and
  added an integration test for the startup source-mismatch rejection path.
- Canonical logs: full `98 passed in 42.05s`, targeted `23 passed in 38.26s`,
  receipt `4 passed in 0.15s`.
- No training, Stage2 launch, Stage3/4/R2, replay, rerank or postprocess.
