# Issue #1192 contract: local-only anti-rework gates

- **Hook path**: `git config core.hooksPath` must be exactly `.githooks`; otherwise
  `.githooks/pre-commit` and `.githooks/pre-push` print the repair command and
  exit non-zero. Both hooks are version-controlled.
- **Receipts**: only `pytest_full.txt` and other `.txt` evidence are allowed.
  `tools/research/generate_receipt.py` performs one pytest run, derives
  STATUS/REPORT/RUN_LOG counts and duration from that log, writes both hash
  manifests, stages the receipt, and calls `verify_receipts.py`.
- **Verifier**: current-HEAD paths must be tracked and hash-exact. A historical
  snapshot is declared under `MODULE_CHECKS.json -> historical` and is verified
  only with `--historical`, via `git show <commit>:<path>`.
- **No-host gate**: changed candidate trees run `pytest tests` in a copy without
  the repository's `assets/`; a missing `skipif` fails the hook.
- **Startup gate**: `tools/stage2_runtime/service.py` calls
  `export_contract.check_tree(tree)` before source freezing and training.
- **No cloud CI**: `.github/workflows/` is absent; no training, evaluation,
  Stage2/3/4, R2, replay, or postprocess is performed.
