Issue #1199 completed without training.

- #1196 support/recovery now use disjoint train-only penultimate/final slices; zero-support edges are filtered before ranking; host k=107 and group2/3 match exactly.
- Non-empty backfill regression and `@pytest.mark.skipif` host guard added; report pair counts corrected.
- #1197 synthetic tests no longer skipped; log label fixed; receipt refreshed.
- #1196 44 passed (no-host 42/2 skipped); #1197 45 passed (no-host 44/1 skipped).
- All #1193-#1197 receipts pass current and --historical; no Stage2/3/4, SID export, evaluation, replay or training.
