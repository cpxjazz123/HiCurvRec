# Issue #888 REPORT — ACM AE badge evaluation (no training)

## 1. Method

`build_badge_evaluation.py` snapshots every file under issue855..887, re-runs the issue887
release-tag readability test, re-hashes the PDF, the 422-file release manifest and the in-memory
archive, and maps the three ACM badges to frozen evidence:

- **Available**: 422-file manifest + digest, 379-file manifest, README, deterministic archive with
  422/422 restore, citation draft;
- **Functional**: issue886 19-suite / 75-test closure, issue883 16-suite / 62-test AE entry,
  RELEASE_TAG_READY;
- **Reusable**: reproduction guide, manifest/README, deterministic archive and a clean
  `CITATION_V23.cff` (CFF 1.2.0 draft).

## 2. Result

**AE_BADGES_READY = true** — Available PASS, Functional PASS, Reusable PASS.

- issue887 post-commit self-test: 4 passed;
- invariants unchanged: PDF `4c129a50…`, 422-file digest `6bc8d285…`, archive `84a39626…`;
- issue855..887 snapshot: zero changed paths;
- CITATION_V23.cff parses as CFF with the expected keys and repository URL, zero absolute
  paths/secrets/private IPs.

## 3. Verification

`test_badge_evaluation.py`: **4 passed** — badge matrix/self-check, re-hashed invariants and evidence
files, badge checks equal their source JSONs, and the citation/tamper checks.
