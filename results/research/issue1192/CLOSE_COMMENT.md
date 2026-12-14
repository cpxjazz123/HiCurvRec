## #1192 local gates complete (no CI, no training)

- Added versioned `.githooks` fail-closed commit/push gates with hook-path
  validation, receipt verification and export/SHA tests.
- Added single-entry `generate_receipt.py` (one pytest -> .txt -> receipts ->
  verifier).
- Stage2 startup now calls the shared `export_contract.check_tree`; CI
  workflows removed.
- Local gate suite: **11 passed**; receipts 1187-1190 verify.
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation.
