# Issue #455 run log

- 2026-12-02: read issue; mode BUILD (explicit gate-fix authorization).
- Restored `archive_ready` to require no issues, changed missing
  `decode_trace_manifest.json` to FAIL, removed the uploader log fallback.
- Added audit tests for missing terminal, complete terminal, log-only, and
  missing manifest; added merge namespace negatives; added uploader terminal test.
- Annotated R2 189/190/191 as archived under the relaxed gate.
- Tests: audit+merge 16 passed; uploader terminal 5 passed; codec 6 passed.
- Commit `7c0f506f0` (restored gates, tests, ledger annotation).
