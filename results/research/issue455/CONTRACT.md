# Issue #455 contract

- Mode: `BUILD` — the issue explicitly authorizes restoring public Stage4 gates.
- Scope: `tools/stage4/audit.py`, `results/research/issue139/upload_stage3.py`,
  their tests, and append-only gate annotations.
- Required: no `archive_ready` with any non-PASS issue; missing
  `decode_trace_manifest.json` is blocking; no log-only completion fallback.
- Forbidden: new training, replay, rewritten archives, or accepting #449 scores.
