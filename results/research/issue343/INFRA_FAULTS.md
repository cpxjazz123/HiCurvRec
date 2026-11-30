# Issue #343 — INFRA_FAULTS (FROZEN)

## F1: the baseline-inherited `tests/test_r48k_geometry.py` fails

- The candidate tree (`TIGER_2018_midpt75_rq`, copied from the frozen baseline) carries the
  baseline's geometry tests. Three of them fail:
  - `test_kappa_one_agrees_with_the_frozen_contract`: `FileNotFoundError` on
    `stage2_RQ-VAE/TIGER_mixed_rq/model/poincare_contract.py` — the test hard-codes a sibling tree
    that CLAUDE §90 / skill §1.0a archived under `_archive/`; the same test fails in the frozen
    baseline tree itself (verified: `baseline/TIGER_2018_beh_rq/tests/test_r48k_geometry.py`
    2 failed / 5 passed with the same errors).
  - `test_the_table_loads_through_the_markers_and_lookup_works`: `1.3177 < 0.15` assertion — also
    pre-existing in the frozen baseline.
- Impact: none on the #343 mechanism. The acceptance-relevant tests are the midpoint suite (12),
  the mutation suite (6) and the new behavior-weight tests (2), all passing; the machine admission
  is `check_entry` (the real one-epoch entry) and `check_graph` (N/A).
- Tried: re-running the baseline's own copy (read-only) reproduces the failures, proving they
  predate #343. No public framework file was modified (FROZEN).
