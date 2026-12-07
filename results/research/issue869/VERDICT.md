# Issue #869 VERDICT — external baseline comparison delivered

**C1–C2 satisfied. No training; no candidate/model/tools/Stage3/assets edits.**

- BASELINE_COMPARISON_V23.json/md + LATEX_BASELINE_COMPARISON_TABLE.tex: 27 rows = `base_rq` +
  every completed canonical external reproduction arm (21) + the five K_geo v23 arms, all filtered
  to the frozen protocol (24,772 rows, 150 epochs; beam 20/seed 42 are the frozen trainer constants).
- Latest completed generations: base_rq 2,093; v23 2,497/2,372/2,414/2,289/2,292 (mean 2,372.80,
  best 2,497); external arms 1,286-2,422 (mean 1,940.24) with per-row deltas vs base_rq, the v23
  best and the v23 mean.
- Roster completeness is machine-checked: every `stage2_RQ-VAE/reproduce/` tree with a completed
  protocol generation is a row; the only tree without one (`TIGER_2018_hidvae_rq`) is recorded in
  `roster.excluded` with its reason.
- Where the R2-archived generation differs from the latest completed run, the table notes both
  numbers and generations (verified against the ledger SIDs).
- test_baseline_comparison.py re-opens every artifact and matches the table cell by cell, including
  the archived-generation fields and the roster: **4 passed**.
