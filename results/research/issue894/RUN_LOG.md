# Issue #894 RUN_LOG — sanitized tarball restore (read-only, no training)

Issue body sha256 `3107e45b8a0858d961645630c8d88942c91b6b4ab327a2469c89a6828137338c`.
INFRA_MODE = FROZEN; training NOT required and explicitly forbidden. Mechanism change scope = empty.

## Plan

1. Snapshot `results/research/issue855..893/**` (sha256, exclude caches). Expected 715 files,
   digest `2ae9f7dd…` at freeze time.
2. Re-run `results/research/issue893/test_sanitized_release_export.py` (6 passed) → `PYTEST_893_REVERIFY.log`.
3. In memory rebuild the sanitized stream via #893's exporter; verify `f5ea7a72… / 2,522,069 B`.
4. Independent in-memory tarfile restore: 422 members; 418 hashes == manifest == worktree; 4 sanitized
   members == original.replace(root, `<REPO_ROOT>`), sha == #893 report, `ast.parse`/`json.loads` ok,
   zero absolute path / secret / private IP / root-prefix hits.
5. Re-snapshot; require `changed_paths=[]`. Write `SANITIZED_TARBALL_RESTORE_V23.json`, `VERDICT.md`,
   `test_sanitized_tarball_restore.py`; run pytest.

## Log

- 2026-12-08: frozen CONTRACT, issue body sha256 recorded. Snapshot probe: 715 files / `2ae9f7dd…`.

## Results (2026-12-08)

- `python3 results/research/issue894/verify_sanitized_restore.py` → `sanitized_restore_pass=true` (12.91 s).
  - C1: issue893 suite re-run exit 0, `6 passed`; PDF/422/original/sanitized hashes unchanged.
  - C2: rebuilt sanitized stream `f5ea7a72…/2,522,069 B`; 422/422 members restored;
    418 member hashes match manifest and worktree; names sorted; metadata clean.
  - C3: 4 sanitized members match original.replace(root, `<REPO_ROOT>`); sha match #893;
    ast.parse/json.loads ok; compliance 0/0/0/0.
  - C4: 715 files, digest `2ae9f7dd…` before == after, `changed_paths=[]`.
- `pytest results/research/issue894/test_sanitized_tarball_restore.py -q -p no:cacheprovider` → **5 passed** (18.61 s).
- Red phase: collection error (report absent), see `PYTEST_RED.log`.
