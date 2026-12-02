# Issue #455 diagnosis

## Observation

Commit `1212f639e` fixed the raw/token SID comparison but also widened three
gates: `archive_ready` no longer required `not issues`, `trace_manifest` absence
was a WARN, and the uploader accepted `stage3_completed_epochs=150` plus the log
text `Epoch 150/150` when the metrics stream had no terminal event.

## Competing explanations

| ID | Explanation | Status | Evidence |
|---|---|---|---|
| H1 | The namespace fix is correct; the completion gates were widened independently | RESOLVED | merge/audit both call `raw_to_token`; code diff at `1212f639e` |
| H2 | Missing terminal metrics is harmless because `HG_Rec.log` says 150/150 | REFUTED | `test_log_line_does_not_replace_terminal_event`, `test_nonterminal_metrics_are_rejected` |
| H3 | Missing trace manifest can be treated as non-blocking | REFUTED | `test_missing_trace_manifest_is_blocking` |
| H4 | R2 189/190/191 are valid candidate acceptance | REFUTED | three entries annotated `gate_annotation.gate=RELAXED`, `candidate_acceptance=NOT_EVIDENCE` |

## Restored contract

- `archive_ready = verdict == "PASS" and not issues and merged`.
- Metrics terminal event remains WARN for verdict but blocks archive; the log
  string is not evidence.
- Missing `decode_trace_manifest.json` is `FAIL`.
- `upload_stage3.require_terminal_metrics` accepts only a final
  `train_end`/`test` event.
- Same-run trace identity checks (manifest, four identity receipts, hashes,
  world/batch/epoch/seed/beam, row coverage) remain unchanged.

## Evidence

See `VERDICT.md` and `RUN_LOG.md`.
