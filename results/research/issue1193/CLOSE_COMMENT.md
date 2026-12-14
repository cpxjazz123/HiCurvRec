## #1193 SHA lock repairs complete (no training)

- Missing/empty `expected_sha` now fails closed for Stage2 and Stage3.
- `stage3_start` MCP args expose `expected_sha`.
- Added missing/mismatch/dirty SHA tests; collision tests use a locked stub.
- `issue1192` summarizes the no-host gate: 64 passed, 16 skipped, 7.40s.
- SHA gate tests **11 passed**; receipts 1187-1192 verify.
- No Stage2/SID/Stage3/Stage4/R2 training or evaluation.
