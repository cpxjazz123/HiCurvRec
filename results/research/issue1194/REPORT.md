# Issue #1194 report: Stage2 runtime products no longer deadlock Stage3 (no training)

- `.gitignore` now excludes runtime product directories:
  `results/stage2_RQ-VAE/_runs/*/`, Stage2 arm logs, Stage3 logs and checkpoints.
- `tools/mcp_shared/sha_lock.py` still checks `git status --porcelain
  --untracked-files=all`, so ignored immutable run products do not block the
  next formal launch while any source/script/test change still does.
- Regression test creates a clean repo, writes a simulated
  `results/stage2_RQ-VAE/_runs/run1/workspace.json`, and verifies the SHA lock
  passes; a new untracked source file is then rejected.
- `issue1193` receipt re-verified with `verify_receipts.py`.

## Verification

- SHA/runtime lock tests: **9 passed**.
- `verify_receipts.py results/research/issue1193`: OK.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation or replay.
