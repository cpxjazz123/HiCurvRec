## Issue #1155 evidence alignment

- Actual test count is **25** (18 in test_v60_shape + 7 in test_v60f); `tests/pytest_v60.log` records `25 passed`.
- `tests/test_v60f.py` actual SHA-256 is `2b23b021…`; `MODULE_CHECKS.json` pins that byte-exact file plus the 25-test log.
- `STAGE2_MANIFEST.json` now lists all four `model/*.py` hashes; `.sha256` recomputed and `stage2_changed=0`, L1 mismatches 0.
- `check_hashes.py` re-verifies all pinned files and the manifest digest (18 files, `bad=[]`).
- `S_single=2,166` documented as prior single-card 1024x4, seed 42, 1000 ep + Stage3 150 ep reference; primary gate remains Phase 1 `2,136`.
- No mechanism/model/training code changed; no Stage2/SID/Stage3/Stage4/R2 run.

HEAD will be reported after push.
