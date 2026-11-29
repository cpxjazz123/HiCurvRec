## Backfill: all 8 four-piece SIDs are now in R2 (116–123)

The five missing sets (six SIDs: base_rq, rq, rgeo_rq, beh_rq/2ad97bf6, beh_rq/34480456,
beh_rq/dcb68899) were archived after the audit:

| number | arm | SID sha256 | note |
|---|---|---|---|
| 118 | TIGER_2018_rgeo_rq | 6bc50007… | clean binding |
| 119 | TIGER_2018_base_rq | c2421a21… | binding infra drift recorded |
| 120 | TIGER_2018_rq | 0c29570d… | binding infra drift recorded |
| 121 | TIGER_2018_beh_rq | a75ce44b… | drift recorded; same-protocol run R@10 0.077184 |
| 122 | TIGER_2018_beh_rq | da4a8cac… | drift recorded; `num_epochs=0` protocol-inconsistent run (R@10 0.080090; duplicate generation 19-14-30 R@10 0.004642 stays in logs) |
| 123 | TIGER_2018_beh_rq | a4aae887… | drift recorded; same-protocol run R@10 0.103585 |

Tool changes in `results/research/issue139/upload_stage3.py`:

* `--generation <run-dir | test_final.json>` — pins one completed Stage3 run for arms with several
  generations; ambiguity without it stays an error, foreign-arm paths are rejected.
* `--allow-binding-drift` — re-certifies a binding whose imported repository sources changed after
  the run. The candidate source snapshot and every identity (SID, checkpoint, export manifest,
  archived binding hash, audit) must still match exactly; only the infrastructure hashes may move,
  and the per-file `recorded`/`current` pairs are archived as `binding_drift.json` in the code
  directory and listed in the ledger entry. Any other binding failure still fails closed.
* `--note` — free-form ledger note (used for the protocol-inconsistent generation).

Tests: `results/research/issue308/tests/test_upload_tool.py` (ambiguity, exact generation, foreign
generation rejection, drift diff + re-certification). R2 re-audit: 123 numbers, 3,760 objects,
8/8 SIDs matched. `R2_AUDIT_308.json` and `AUDIT_308.json` refreshed.
