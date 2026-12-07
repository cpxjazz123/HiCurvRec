# Issue #895 RUN_LOG — grand closure (read-only, no training)

Issue body sha256 `807af5f7951eb6da2fe76e75b0391c47e23b98ff3a90843a40594a05aa9c788c`.
INFRA_MODE = FROZEN; training NOT required and explicitly forbidden. Mechanism change scope = empty.

## Plan

1. Precheck: run `issue894/test_sanitized_tarball_restore.py` (5 passed).
2. Snapshot `results/research/issue855..894/**` (731 files, digest `2c0f483d…` at freeze time).
3. Run all 34 `test_*.py` suites sequentially with JUnit XML; after each suite restore every changed
   pre-existing file and delete newly created files (keeps manifest checks valid; handles issue875 PDF/log
   and issue864/867/870 build artifacts).
4. Verify four invariants: PDF `4c129a50…`, 422 digest `6bc8d285…`, original archive `84a39626…`,
   sanitized archive `f5ea7a72…`.
5. Re-snapshot; require `changed_paths=[]`. Write `AE_GRAND_CLOSURE_V23.json/md`,
   `test_ae_grand_closure.py`; run pytest.

## Log

- 2026-12-08: frozen CONTRACT, issue body sha256 recorded. Snapshot probe: 731 files / `2c0f483d…`, 34 suites.

## Results (2026-12-08)

- `python3 results/research/issue895/run_all_34_suites.py` → `grand_closure_pass=true` (139.50 s).
  - Precheck: issue894 suite `5 passed`.
  - 34 suites / 140 tests / 140 passed / 0 failed / 0 errors / 0 skipped; suites wall 93.21 s.
  - Restored issue875 PDF + `.log` (2); removed 9 new build artifacts.
  - Invariants: PDF `4c129a50…`, 422 `6bc8d285…`, original `84a39626…`, sanitized `f5ea7a72…`; match.
  - Snapshot: 731 files, `2c0f483d…` before == after, `changed_paths=[]`.
- `pytest results/research/issue895/test_ae_grand_closure.py -q -p no:cacheprovider` → **5 passed** (3.30 s).
- Red phase: collection error (report absent), see `PYTEST_RED.log`.
