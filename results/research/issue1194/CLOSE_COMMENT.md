## #1194 runtime-artifact SHA deadlock repaired (no training)

- Added versioned ignore rules for `results/stage2_RQ-VAE/_runs/` and
  `results/stage3_T5Train/*/logs/`, plus `determinism_gate.json`.
- The SHA lock still rejects every non-whitelisted source/test/config change.
- New integration test writes a Stage2 `_runs/.../workspace.json` and Stage3
  logs, then proves `assert_clean_expected_sha` and `tool_stage3_start` get past
  the lock; a new untracked source file still fails closed.
- `results/research/issue1193` verified at the current receipt state:
  `OK ... paths=18 logs=2`.
- Gate/integration suite: **40 passed**.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation, replay or rerank.
