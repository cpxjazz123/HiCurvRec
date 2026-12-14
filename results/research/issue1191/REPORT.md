# Issue #1191 report: anti-rework hard gates (no training)

## Implemented

- `tools/stage2_runtime/verify_receipts.py`: fail-closed receipt checker.
  - every MODULE_CHECKS/source_hashes path must be tracked by `git ls-files`;
  - every declared SHA-256 must match;
  - the canonical pytest `.txt` log's pass count/duration must equal
    `STATUS.json`, and `REPORT.md`/`RUN_LOG.md` must state the count;
  - `.log` receipt paths are rejected.
- `.github/workflows/no-host-assets.yml`: clean-container receipts, shared
  export-contract and candidate tests.
- `tools/stage2_identity/export_contract.py`: shared rejection of model
  bypass, zero-padded L4, and curvature/test override kwargs.
- `stage2_start` accepts `expected_sha`; it refuses a mismatched HEAD or a
  dirty worktree before dispatch. Completion receipts now include `seed`.
- New tests: `test_verify_receipts.py`, `test_expected_sha.py`,
  `test_export_contract.py`, plus completion receipt seed coverage.

## Verification

- Gate tests: **12 passed**, exit 0.
- `verify_receipts.py --dir results/research/issue1190`: **ok** with 41 files.
- Existing v64 candidate suite: **80 passed** (previous canonical log).
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation or replay.
