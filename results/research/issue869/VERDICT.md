# Issue #869 VERDICT — external baseline comparison delivered

**C1–C2 satisfied. No training; no candidate/model/tools/Stage3/assets edits.**

- BASELINE_COMPARISON_V23.json/md + LATEX_BASELINE_COMPARISON_TABLE.tex: base_rq, the ten
  reproduction baselines (LETTER, CoST, QuaSID, HG-Rec, Guided, DRQ, R3-VAE, GRIT, Rotation Trick,
  QINCo) and the five K_geo v23 arms, all filtered to the frozen protocol (24,772 rows, 150 epochs;
  beam 20/seed 42 are the frozen trainer constants).
- Latest completed generations: base_rq 2,093; v23 2,497/2,372/2,414/2,289/2,292 (mean 2,372.80,
  best 2,497); external baselines 1,704–2,383 with per-row deltas vs base_rq, the v23 best and the
  v23 mean.
- Where the R2-archived generation differs from the latest completed run, the table notes both
  numbers and generations (verified against the ledger SIDs).
- test_baseline_comparison.py re-opens every artifact and matches the table cell by cell, including
  the archived-generation fields: **3 passed**.
