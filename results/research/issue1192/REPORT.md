# Issue #1192 report: local anti-rework loop (no CI, no training)

- `.githooks/pre-commit` and `.githooks/pre-push` fail closed unless
  `core.hooksPath=.githooks`; they verify changed receipt dirs and run the
  export/SHA gates.
- `tools/research/generate_receipt.py`: single entry point runs one pytest,
  writes the only `.txt` log, STATUS/REPORT/RUN_LOG, MODULE_CHECKS and
  source_hashes, then invokes `verify_receipts.py`.
- `tools/stage2_runtime/service.py` calls `export_contract.check_tree` before
  snapshot/launch, so a model= or zero-L4 export bypass cannot start training.
- `.github/workflows/` was removed; `verify_receipts.py` treats missing
  historical workflow paths as historical snapshots.
- New local gate tests: hooks, receipt generator, export contract, sha lock.

## Verification

- Local gate suite: **11 passed**, exit 0.
- Receipt verifier: issue1187-issue1190 all OK.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation or replay.
