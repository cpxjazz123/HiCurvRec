# Issue #1202 report: event-level split and main wiring

## Fixed

- Construction uses event-level train rows before each user's last two rows;
  evaluation transition keys are excluded. Support edges remaining from earlier
  histories are allowed; support/evaluation keys are disjoint; val/test untouched.
- Host groups: construction 74,565 edges; support overlap 2,104; evaluation
  overlap 1,482 (excluded); base 68,920; filtered 5,645; low curvature 1,729;
  **k=7** positive-support backfills. Groups 2/3 both 68,927 edges with 7
  uniform-weight-1 backfills; group1/2/3 targets differ.
- Group 3 target SHA-256
  `e7f803a69293f1b8bea88eaa9378de60e4695971b6f2224c2b57f35255e9024c`.
- Added `test_build_main_wires_event_split_and_nonempty_groups`, which calls
  `build_issue1196.main()` end-to-end with injected target factory and asserts a
  non-empty k=1 backfill.

## Verification

- #1196: **52 passed in 27.39s**; no-host **48 passed, 4 skipped in 6.92s**
- #1197: **45 passed in 8.93s**; no-host **44 passed, 1 skipped in 9.17s**
- `#1196`, `#1197`, `#1200`, `#1201` receipts pass `verify_receipts.py`.
- No training, Stage2/3/4, SID export, evaluation or replay.
