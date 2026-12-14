# Issue #1202 verdict

| Requirement | Result | Evidence |
|---|---|---|
| Event/row-level split | PASS: construction 74,565; support overlap 2,104; no global support deletion | `groups_stats.json` |
| Evaluation isolation | PASS: 1,482 construction collisions removed from offline evaluation; 20,189 pairs remain | `groups_stats.json` |
| Nonempty backfill | PASS: k=7; groups 68,920 / 68,927 / 68,927 | `groups_stats.json` |
| Entry wiring test | PASS: host `build_payload` test observes k>0 and larger group 2/3 | `pytest_full.txt` |
| Receipts | PASS: #1196/#1197/#1200/#1201 verification | `receipts_verify.txt` |
| Scope | PASS: no training/eval/Stage2/3/4/R2/replay | logs |
| Model/codebook | PASS: 4/4 and 256/256/256 | candidate check |
