# AE_BADGE_EVALUATION_V23 — ACM Artifact Evaluation self-assessment

Repo SHA `484e21a584200a62fd9d5f7a40d46d7c9f3bf874` · generated 2026-12-07T20:35:46.710472+00:00

## AE_BADGES_READY = true

| badge | status | evidence |
|---|---|---|
| **Available** | **PASS** | `results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json`, `results/research/issue880/RELEASE_MANIFEST_V23.json`, `results/research/issue878/README_V23_ARTIFACT.md`, `results/research/issue885/RELEASE_TARBALL_CHECK_FINAL.json`, `results/research/issue888/CITATION_V23.cff` |
| **Functional** | **PASS** | `results/research/issue886/FINAL_CLOSURE_V23.json`, `results/research/issue883/AE_VERIFY_FINAL_REPORT.json`, `results/research/issue887/RELEASE_TAG_READINESS_V23.json`, `results/research/issue875/build_test/PAPER_EXPERIMENTS_WITH_FIGURES.pdf` |
| **Reusable** | **PASS** | `results/research/issue860/REPRODUCE_GUIDE_V23.md`, `results/research/issue878/README_V23_ARTIFACT.md`, `results/research/issue888/CITATION_V23.cff`, `results/research/issue884/RELEASE_MANIFEST_V23_FINAL.json`, `results/research/issue885/RELEASE_TARBALL_CHECK_FINAL.json` |

## Checks

### Available
- manifest_files: 422
- manifest_digest: 6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543
- archive_verdict: DETERMINISTIC_MATCH
- archive_restored: 422
- readme_present: True
- citation_present: True

### Functional
- closure_suites: 19
- closure_tests: 75
- closure_passed: 75
- closure_failed: 0
- closure_skipped: 0
- ae16_suites: 16
- ae16_passed: 62
- release_tag_ready: True

### Reusable
- reproduce_guide: True
- readme: True
- citation_clean: True
- citation_keys_ok: True
- archive_deterministic: True
- manifest_files: 422

## Post-commit recheck

- issue887 self-test: exit 0, 4 passed = true;
- PDF `4c129a50779fcd4d764d42d130b8aa2e156c7cb3f89d2d0c8badbc104b9cc8d3`, 422-file digest `6bc8d2852f65143a5c73780d497c52671d2ec57a217cc8b633ad100f80159543`, archive `84a396265cabcc5ae82b09ba54d25fa57a747eb5935028451ca933c9ea294f91`; match = true;
- issue855..887 files snapshotted: 561, changed = [];
- CITATION_V23.cff: `5490e37b961df41a4ac36d819c66f75574ac30817350e7c2a0af09105ee55175`, clean = true.

