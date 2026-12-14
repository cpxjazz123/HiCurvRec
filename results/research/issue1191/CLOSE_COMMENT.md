## #1191 closeout

- Added `verify_receipts.py`: tracked-path, SHA-256, no-`.log`, canonical
  counts/duration checks; #1187–#1190 PASS.
- Added clean-runner GitHub Actions gate and shared `export_contract.py`
  (plain-model, zero-L4, curvature-bypass checks).
- Added `sha_lock.py` and wired `expected_sha` into Stage2/Stage3 starts;
  dirty worktrees or SHA mismatches fail closed.
- Gate tests: `13 passed in 3.17s`; full v64: `80 passed in 62.55s`.
- No training, Stage2/3/4, R2, evaluation, replay, rerank or postprocess.
