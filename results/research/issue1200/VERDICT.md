# Issue #1200 verdict

| Requirement | Result | Evidence |
|---|---|---|
| Exact Balanced Forman formula | PASS: C4=0, triangle=0.5, bridge=-4/3 | `pytest_full.txt`, `pytest_reference.txt` |
| Train-only construction | PASS: 70,979 edges from pre-last-two rows; no full-graph load | `groups_stats.json`, `build_issue1196.txt` |
| Evaluation isolation | PASS: 21,671 evaluation keys excluded; support/eval disjoint | `groups_stats.json`, builder assertions |
| Real matrix backfill weights | PASS: groups 2/3 64,386 edges; k=0; weight 1.0 | candidate tests, `groups_stats.json` |
| Source hashes/receipts | PASS | `issue1196`, `issue1199`, `issue1197` manifests |
| #1197 duration consistency | PASS: close comment 8.93s = canonical log | `issue1197/CLOSE_COMMENT.md`, `pytest_full.txt` |
| Scope | PASS: no training/eval/Stage2/3/4/R2/replay | logs and `STATUS.json` |

`model/*.py` is 4/4 byte-identical to the base; codebooks are `256/256/256`.
