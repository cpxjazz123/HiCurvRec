# Issue #1157 contract - documentation convergence only

**INFRA_MODE = FROZEN.** No Stage2/SID/Stage3/Stage4/R2 execution, no new training
directory, no Stage3 rerank, no tuning, no seeded repeat.

## Deliverables

1. Reclassify #1156 as `NEGATIVE_VALID` in a new ledger while preserving all
   original #1156 files.
2. Record the falsification: frozen SID L1 tokens do not imply frozen Stage3
   behavioral L1 hits.
3. Archive the v51b/v52/v53/v54/v56/v58/v60e/v60g ledger and first-segment stops.
4. Freeze the v60 family/current curvature route; preregister reopening criteria
   and the per-query dump requirement.
5. Keep evidence in `results/research/issue1157/`; verify source hashes.
