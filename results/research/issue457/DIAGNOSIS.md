# Issue #457 diagnosis

## Observation

`stage2_metrics_pos.py` / `stage2_metrics_prune.py` wrote
`report["graph_target"] = target.identity()` and then called
`validate_metrics_binding(report, target)`. Both sides came from the same
`GraphTarget`, so the production check could never fail. The negative test built
an `old_metrics` dict only inside the test. Upload and audit never read the Stage2
`graph_target` at all.

## Competing explanations

| ID | Explanation | Status | Evidence |
|---|---|---|---|
| H1 | The production check is a tautology and consumers never inspect persisted metrics | RESOLVED | code diff; `test_metrics_production.py`; real audit below |
| H2 | The old R2 189/190/191 metrics happen to name the declared targets | REFUTED | real records lack `rule_id` and name `issue378`; helper rejects |
| H3 | A missing source declaration should default to acceptance | REFUTED | `declared_target` raises; uploader test `undeclared...` |

## Fix

- Added `tools/stage4/target_identity.py`: AST-reads `TARGET_REL`,
  `TARGET_SHA256`, `TARGET_DIGEST`, `TARGET_RULE_ID` from
  `stage2_RQ-VAE/<arm>/graphcoord.py` without importing candidate code.
- Metrics scripts validate an existing record before writing; the final write
  still refuses to replace a differing record.
- `upload_stage3.check_stage2_target` requires a Stage2 metrics record whose
  `graph_target` path/hash/digest/rule match the candidate declaration; it writes
  a failure receipt with expected/actual values.
- `tools/stage4/audit.py` adds `stage2_target_identity` as `FAIL` on missing,
  undeclared, or disagreeing identity.

## Evidence

- `pytest tools/stage4/tests/test_audit.py results/research/issue139/test_target_identity_upload.py results/research/issue139/test_upload_terminal.py results/research/issue415/tests/test_merge.py -q` -> 30 passed
- `pytest results/research/issue457/tests/test_metrics_production.py -q` -> 4 passed
- Real `audit_run` on graphpos/prune/low2 generations -> `FAIL`, `archive_ready=False`, each has `stage2_target_identity FAIL`.
