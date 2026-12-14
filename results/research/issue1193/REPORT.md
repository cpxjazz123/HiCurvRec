# Issue #1193 report: mandatory launch SHA lock (no training, no CI)

- `tools/mcp_shared/sha_lock.py` now rejects missing/empty `expected_sha`
  with `ShaLockError`; no unlocked formal path remains.
- `stage2_start` calls the shared lock unconditionally; `stage3_start` already
  used it and now exposes `expected_sha` in its MCP arg table.
- New tests cover missing/mismatched/dirty SHA for Stage2 and missing SHA for
  Stage3; the Stage3 collision tests inject a locked stub.
- `issue1192` now summarizes the no-host-asset gate:
  **64 passed, 16 skipped, 7.40s, exit 0**.
- Receipts issue1187-1192 all verify.

## Verification

- SHA gate tests: **11 passed**, 1.02s.
- No Stage2/SID/Stage3/Stage4/R2 training, evaluation or replay.
