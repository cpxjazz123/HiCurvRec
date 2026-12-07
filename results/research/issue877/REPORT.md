# Issue #877 REPORT — one-command AE verification (no training)

## 1. Method

`ae_verify_all.py` runs the 11 core read-only suites (issue855/857/858/863/865/868/869/872/873/875/876)
with `python3 -m pytest -q --junitxml`, persists each log before launch and parses the JUnit XML for
per-suite tests/passed/failed/errors/skipped and pytest time, plus wall time. It writes
`AE_VERIFY_REPORT.json`/`.md` and exits 0 only when `AE_READY` is true (all suites exit 0, zero
failed/errors/skipped). The issue876 suite re-verifies the 287-file / 3,028,086-byte SHA-256 manifest.

A real reproducibility defect surfaced on the first run: issue875's `test_two_pass_pdflatex`
recompiles `build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf`, and pdfTeX embeds a fresh
`/CreationDate` and `/ID`, so the regenerated PDF never matches the hash recorded in the issue876
checklist. `SOURCE_DATE_EPOCH` does not reproduce the committed bytes (verified: different /ID and
date format). The runner therefore snapshots the tracked PDF before the run and restores the exact
bytes after the issue875 suite, keeping the checklist valid and the AE command idempotent; the report
records the restored path.

## 2. Result

**AE_READY = true**: 11 suites, **41 tests, 41 passed, 0 failed, 0 errors, 0 skipped**, 11.12 s wall
(second run). A second consecutive run is also AE_READY with the PDF restored to its committed
SHA-256 (`4c129a50…`), proving idempotence. `test_ae_verify_report.py` cross-checks the report against
the JUnit XMLs, logs and the 287-file checklist: **4 passed**.
