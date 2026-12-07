# Issue #868 VERDICT — full reference provenance delivered

**C1–C2 satisfied. No training; no candidate/model/tools/Stage3/assets edits.**

- REFERENCE_PROVENANCE_V23.json/md: **60 references**, **60/60 verified** — every frozen Euclidean
  baseline (single or three-seed), Stage-1 reference, historical single-kernel arm, base_rq and the
  R2 163/123 cross-era references, each traced to its Issue, arm directory, Stage3 generation,
  `test_final.json`, measured hits@10/R@10, SID SHA-256 and the R2 ledger number where archived.
- test_reference_provenance.py: re-executes each artifact (hits = round(recall × n_eval), R@10, SID
  SHA, ledger entry) and asserts equality with issue857 MAIN_TABLES.json for every baseline seed/mean,
  Stage-1, best historical and shared reference: **3 passed**.
