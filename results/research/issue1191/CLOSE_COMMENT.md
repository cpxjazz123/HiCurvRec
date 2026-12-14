## #1191 infrastructure gates complete (no training)

- Added fail-closed receipt verifier (`verify_receipts.py`): tracked paths,
  SHA-256 and pytest count/duration/status consistency.
- Added no-host-assets CI workflow, shared export contract, and `expected_sha`
  + clean-worktree hard lock for `stage2_start`.
- Completion receipts now carry `seed`.
- Gate tests: **12 passed**; latest receipt `issue1190` verifies ok (41 files).
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation.
