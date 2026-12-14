# Issue #1199 report: independent #1196 validation and #1197 test isolation

## #1196 fixes

- `temporal_splits` uses disjoint train-only slices: penultimate row for
  edge-selection support, final row for offline recovery; validation/test are
  never read.
- `build_groups` filters `support > 0` before ranking; host k is now **107**
  positive-support low-curvature edges (not a forced 256).
- Non-empty backfill test asserts `k > 0`, zero-support exclusion, and exact
  group 2/3 edge-count/weight match. Host test uses `@pytest.mark.skipif`.
- `groups_stats.json`/`REPORT.md` now record 22,714 support pairs and 22,630
  evaluation pairs, with per-group recovery pair counts 22,489/22,524/22,493.

## #1197 fixes

- Module-level `skipif` removed; synthetic diffusion tests always run and only
  the host target test is skipped without assets.
- Trainer log labels changed to `whole_graph_diffusion_coordinate`.
- `.gitignore` hash refreshed; receipt passes.

## Verification

- #1196: **44 passed in 7.53s**; no-host **42 passed, 2 skipped in 7.23s**.
- #1197: **45 passed in 34.22s**; no-host **44 passed, 1 skipped in 9.17s**.
- All #1193-#1197 receipts pass current and `--historical` verification.
- No training, Stage2/3/4, SID export, evaluation or replay.
