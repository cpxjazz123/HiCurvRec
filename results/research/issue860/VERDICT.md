# Issue #860 VERDICT — reproduction guide delivered

**C1–C2 satisfied. No training; no candidate/model/tools/Stage3/assets edits.**

- REPRODUCE_GUIDE_V23.md: environment, the five frozen arm directories with Git/target/SID/
  checkpoint SHAs, Stage4 audit ids and R2 directories; a runnable model/*.py 20/20 zero-diff script;
  the offline single-operator verification commands (issue855/857/858/859 tests); and the exact
  Stage2 (per-rank 1024, global 4096, 1000 epochs, seed 42) -> C3 gate (collision < 0.4) -> Stage3
  (150 epochs, seed 42, beam 20, in-test trace) -> Stage4/R2 command templates, plus the expected
  hits and first-loss values.
- test_reproduce_guide.py: manifest paths and arm mapping, SHA tokens vs FINAL_AUDIT_INDEX.json,
  required hyperparameters and results, and every backticked repository path: **5 passed**.
