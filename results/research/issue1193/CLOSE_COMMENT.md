## #1193 SHA lock repairs complete (no training)

- Missing, empty, whitespace and malformed `expected_sha` now fail closed for
  Stage2 and Stage3; the SHA lock no longer has an opt-out return path.
- `stage3_start` MCP args expose `expected_sha`.
- Added Stage2/Stage3 refusal tests.
- Gate suite: **36 passed**.
- No-host candidate suite: **64 passed, 16 skipped in 79.78s**.
- `issue1192` now records its no-host summary: 64 passed, 16 skipped, 7.40s.
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation.
