# Issue #1191 report: anti-rework hard gates (no training)

## Implemented

- `tools/research/verify_receipts.py`: fail-closed receipt verifier.
  All manifest paths must be git-tracked, SHA-256 must match, `.log` receipts
  are rejected, and the pytest `.txt` count/duration must agree with
  STATUS/REPORT/RUN_LOG.
- Cloud CI is not part of the current HEAD. The former workflow snapshot is
  recorded as a historical receipt entry and checked only with
  `verify_receipts.py --historical`; local hooks are authoritative.
- `tools/mcp_shared/sha_lock.py`: clean-worktree + exact `expected_sha` lock.
- `tools/stage2_runtime/service.py`: `stage2_start` accepts `expected_sha` and
  refuses a dirty/mismatched worktree; receipts include `seed`.
- `tools/stage2_identity/export_contract.py`: shared rejection of model
  bypass, zero-padded L4 and override kwargs.

## Verification

- Gate suite: **13 passed in 3.17s**, exit 0.
- Receipt verifier passed for issue1187, issue1188, issue1189, issue1190.
- Candidate v64 suite: **80 passed in 62.55s**.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation or replay.
