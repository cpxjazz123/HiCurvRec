# Issue #1155 report - evidence alignment only

## Scope

No mechanism, model, training, or Stage2/Stage3 code was changed. The issue fixes
one stale test hash/count and the empty `model_files` evidence in the v60f export
manifest, and records the S_single comparison protocol.

## Changes

- Removed the extra ad-hoc regression test added after the v60f audit, returning
  the candidate suite to **25 tests = 18 `test_v60_shape.py` + 7 `test_v60f.py`**.
- Reran the final candidate suite; `tests/pytest_v60.log` records **25 passed**.
- `tests/test_v60f.py` is now `2b23b021cbf951d679b0fb694612f89df1d3480adbb231117013994dc203e8ee`.
- `MODULE_CHECKS.json` pins the final `test_v60f.py`, `pytest_v60.log`,
  `pytest_v60f.log`, the manifest pair, and the verification script.
- `STAGE2_MANIFEST.json` now lists all four `model/*.py` hashes and
  `.sha256` was recomputed; `stage2_changed=0`, frozen L1 mismatches 0.
- `check_hashes.py` re-verifies 18 pinned files and the manifest digest; `bad=[]`.

## Baseline protocol

`S_single=2,166` is documented as the prior single-card reference (micro-batch
1024, four accumulation steps = global 4096, seed 42, 1000 epochs, Stage3 150
epochs). It is a reference only; the primary gate remains Phase 1 `2,136`.

## Validation

- candidate: **25 passed** (`tests/pytest_v60.log`)
- v60f: **7 passed** (`tests/pytest_v60f.log`)
- Stage2 identity: **13 passed**
- hash audit: **18 files, bad=[]**
- no training was run.
