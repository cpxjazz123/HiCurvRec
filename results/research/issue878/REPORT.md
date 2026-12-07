# Issue #878 REPORT — artifact top-level README (no training)

## 1. Method

`build_readme.py` reads the frozen evidence (`issue859 FINAL_AUDIT_INDEX.json`,
`issue857 MAIN_TABLES.json`, `issue877 AE_VERIFY_REPORT.json`, `issue876 ARTIFACT_CHECKLIST_V23.json`)
and writes an English one-page navigation document:

- **Quick verification (1 command)**: `python3 results/research/issue877/ae_verify_all.py`, expected
  11 suites / 41 passed, `AE_READY = true`, re-verifying the 287-file / 3,028,086-byte manifest;
- **Paper materials map**: paper PDF/TeX, appendix source, figures, plot data, external comparison,
  provenance, overhead, refutations, calibration, reproduction guide and the SHA-256 manifest;
- **Five-motif frozen arms and R2 archive**: arm directory, git SHA, hits@10, R@10 and
  `r2:genrec/{428,425,431,432,433}/`, with the five-arm mean 2,372.80 and best 2,497.

## 2. Result

`README_V23_ARTIFACT.md` (sha256 `2f9ecf6c…`). Every referenced path exists at the recorded HEAD.

## 3. Verification

`test_readme_artifact.py`: **4 passed** — English-only, required sections, all referenced repo paths
exist, quick-verification numbers equal the AE report/checklist, and every arm row (directory, git
SHA, hits, R@10, R2) equals `FINAL_AUDIT_INDEX.json` + `MAIN_TABLES.json`.
