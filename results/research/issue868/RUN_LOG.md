# Issue #868 RUN_LOG — reference provenance (no training)

- INFRA_MODE FROZEN; no training; no candidate/model/tools/Stage3/assets edits.
- `build_provenance.py`: reads the five issues' STAGE3_ANALYSIS reference blocks, re-reads every
  referenced test_final.json, records SID SHA/R2 from the artifact and ledger, and cross-checks
  baseline seeds/means, Stage-1, best historical and shared references against issue857
  MAIN_TABLES.json.
- `test_reference_provenance.py`: parses the markdown table and re-executes every artifact.

## Results

- BUILD.log: 60 references, 60 verified, 0 unverified.
- PYTEST.log: 3 passed.
