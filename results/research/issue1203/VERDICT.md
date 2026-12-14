# Issue #1203 verdict

| Requirement | Result | Evidence |
|---|---|---|
| `main()` end-to-end file/SHA test | PASS | `pytest_full.txt`, candidate test |
| Evaluation field semantics | PASS: `evaluation_edges_excluded_from_eval` | builder, `groups_stats.json` |
| No-host skipped verifier | PASS: mismatch regression | verifier tests |
| Receipt coverage | PASS: #1196/#1197/#1198/#1199/#1200/#1201/#1202 | `receipts_verify.txt` |
| Historical #1199 marker | PASS | `SUPERSEDED.md` |
| Scope | PASS: no training/eval/Stage2/3/4/R2/replay | logs |
| Model/codebook | PASS: 4/4 and 256/256/256 | candidate check |
