# Issue #893 RUN_LOG — sanitized release export (read-only, no training)

Issue body sha256 `391726ec493d647fada982d3a4177a6840f976269b406cc39614487fe1fa7e5c`.
INFRA_MODE = FROZEN; training NOT required and explicitly forbidden. Mechanism change scope = empty.

## Plan

1. Snapshot `results/research/issue855..892/**` (sha256, exclude caches). Expected 699 files,
   digest `8f9c3671…` at freeze time.
2. Re-run `results/research/issue892/test_idempotency_seal.py` (5 passed) → `PYTEST_892_REVERIFY.log`.
3. Rebuild the original archive via issue885's `build_archive` → must equal `84a39626… / 2,522,123 B`.
4. Detect the repo-root prefix at runtime; sanitize exactly the 4 historical files (1/5/1/60 = 67 occurrences)
   to `<REPO_ROOT>`; build the sanitized stream twice.
5. Verify 418/422 members byte-identical, 4 changed exactly, metadata clean, two builds identical.
6. Full 422-member compliance scan (absolute path / secret / private IP) → all zero.
7. Re-snapshot; require `changed_paths=[]`. Write `SANITIZED_RELEASE_EXPORT_V23.json`, `VERDICT.md`,
   `test_sanitized_release_export.py`; run pytest.

## Log

- 2026-12-08: frozen CONTRACT, issue body sha256 recorded. Snapshot probe: 699 files / `8f9c3671…`.

## Results (2026-12-08)

- `python3 results/research/issue893/sanitize_release_export.py` → `sanitized_release_export_pass=true` (8.44 s).
  - C1: issue892 suite re-run exit 0, `5 passed`; seal pass=true; PDF/422/archive hashes unchanged.
  - C2: original stream `84a39626…/2,522,123 B`; 4 files / 67 replacements; 418/422 members unchanged;
    sanitized stream `f5ea7a72…/2,522,069 B`, two builds identical.
  - C3: 422 members — absolute paths 0, secrets 0, private IPs 0, root-prefix hits 0; names clean.
  - C4: 699 files, digest `8f9c3671…` before == after, `changed_paths=[]`.
- `pytest results/research/issue893/test_sanitized_release_export.py -q -p no:cacheprovider` → **6 passed** (10.43 s).
- Red phase: collection error (report absent), see `PYTEST_RED.log`.
