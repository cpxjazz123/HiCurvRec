# #1193 fix summary

- `tools/mcp_shared/sha_lock.py`: a missing, blank or malformed `expected_sha`
  now raises `ShaLockError`; no code path returns `locked=False`.
- `tools/stage2_runtime/service.py`: the formal start refuses a missing/blank
  SHA before tree resolution.
- `tools/stage3_runtime/service.py`: the formal start refuses a missing/blank
  SHA and the MCP `stage3_start` args declare `expected_sha`.
- Added SHA tests for missing, empty, whitespace and malformed values.
- `results/research/issue1192` now records the no-host gate summary.
- No training, evaluation, Stage2/3/4, R2, replay or rerank was run.
