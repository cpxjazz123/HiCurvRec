# Issue #1199 verdict

| Requirement | Evidence | Verdict |
|---|---|---|
| Construction/support/evaluation separated; no val/test | `DIAGNOSIS.md`, `groups_stats.json` (`split`, `graph_source`, `used_validation=false`, `used_test=false`) | PASS |
| Evaluation independent of construction graph | `evaluation_edges_excluded_from_construction=1482`, `evaluation_pairs=20189` | PASS |
| Positive support required; no zero padding | `k=5`, `group2_backfill=group3_backfill=5`, zero-support unit test | PASS |
| Non-empty matched groups | group 1 `68,920`; groups 2/3 `68,925`; equal uniform weights | PASS |
| #1197 synthetic tests not skipped | `test_fulldiff.py` host-only `skipif`; no-host `44 passed, 1 skipped` | PASS |
| #1197 label and receipt aligned | `whole_graph_diffusion_coordinate`; receipt verifies `45 passed` | PASS |
| No training/evaluation/Stage2-4/R2/replay | `STATUS.json` and `RUN_LOG.md` | PASS |

## Conclusion

`CORRECTED`.  The mechanism-level defects are fixed without changing model code
or codebook size.  Group 2/3 are honest matched groups with `k=5` positive
support candidates; no zero-support padding is used.
