## Issue #1147 completed - `RETRIEVAL_CURVATURE_CLOSED`

Reused the frozen #1146 top-20 dump and #1143 reciprocal `F_orth` definition;
no re-export, no training, no replay, no tuning.

| item | value |
|---|---:|
| Phase 1 baseline hits@10 | 2,136 |
| observed signed F_orth Borda | **2,135** |
| best of 600 degree-matched controls | 2,140 |
| margin | **-5** |
| pooled p | **0.08319** |

All three gates fail. The reciprocal graph covers only 34,710 of 473,704 real
candidate pairs (438,994 neutral), so the negative result closes the
retrieval-side curvature line as pre-registered. H1 REFUTED, H2 REFUTED,
H3 SUPPORTED.

Evidence: `results/research/issue1147/` (`CONTRACT.md`, `DIAGNOSIS.md`,
`RERANK.json`, `REPORT.md`, `VERDICT.md`, `MUTATIONS.md`, `pytest.log`).
Tests: 9 passed. No Stage2/SID/Stage3/Stage4/R2; no SID/target/graph change.

Commit: `afdd8848e6`; logs: `rerank.log`, `pytest.log`.
